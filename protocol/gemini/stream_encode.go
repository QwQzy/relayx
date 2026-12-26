package gemini

import (
	"strings"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type pendingToolCall struct {
	id        string
	name      string
	signature string
	args      strings.Builder
}

type streamEncoder struct {
	opts         *protocol.Options
	id           string
	model        string
	finalized    bool
	stopReason   ir.StopReason
	usage        ir.Usage
	hasUsage     bool
	pendingTools map[int]*pendingToolCall
	citations    []ir.Citation

	scratchChunk   StreamChunk
	scratchCand    [1]Candidate
	scratchContent Content
	scratchParts   [1]Part
}

var streamEncoderPool = sync.Pool{
	New: func() any {
		return &streamEncoder{
			pendingTools: make(map[int]*pendingToolCall, 4),
		}
	},
}

func (a *Adapter) NewStreamEncoder(opts *protocol.Options) protocol.StreamEncoder {
	enc := streamEncoderPool.Get().(*streamEncoder)
	enc.opts = opts
	enc.id = ""
	enc.model = ""
	enc.finalized = false
	enc.stopReason = ir.StopReasonUnknown
	enc.usage = ir.Usage{}
	enc.hasUsage = false
	clear(enc.pendingTools)
	clear(enc.citations)
	enc.citations = enc.citations[:0]
	if opts != nil {
		enc.id = opts.StreamID
		enc.model = opts.StreamModel
	}
	return enc
}

func (e *streamEncoder) Release() {
	e.opts = nil
	e.id = ""
	e.model = ""
	e.usage = ir.Usage{}
	e.hasUsage = false
	e.scratchChunk = StreamChunk{}
	e.scratchCand[0] = Candidate{}
	e.scratchContent = Content{}
	e.scratchParts[0] = Part{}
	clear(e.pendingTools)
	clear(e.citations)
	e.citations = e.citations[:0]
	streamEncoderPool.Put(e)
}

func (e *streamEncoder) mergeUsage(u *ir.Usage) {
	if u == nil {
		return
	}
	e.hasUsage = true
	e.usage.MergeNonZero(u)
}

func (e *streamEncoder) makeChunk(candIdx int, parts []Part, finishReason string) *StreamChunk {
	ch := &StreamChunk{
		ResponseID:   e.id,
		ModelVersion: e.model,
		Candidates: []Candidate{{
			Index:        candIdx,
			FinishReason: finishReason,
		}},
	}
	if len(parts) > 0 {
		ch.Candidates[0].Content = &Content{
			Role:  "model",
			Parts: parts,
		}
	}
	return ch
}

func (e *streamEncoder) marshalScratchPart(candIdx int, part Part) ([]protocol.StreamFrame, error) {
	e.scratchParts[0] = part
	e.scratchContent = Content{
		Role:  "model",
		Parts: e.scratchParts[:],
	}
	e.scratchCand[0] = Candidate{
		Index:   candIdx,
		Content: &e.scratchContent,
	}
	e.scratchChunk = StreamChunk{
		ResponseID:   e.id,
		ModelVersion: e.model,
		Candidates:   e.scratchCand[:],
	}
	b, err := codec.Marshal(&e.scratchChunk)
	if err != nil {
		return nil, err
	}
	return []protocol.StreamFrame{{Data: b}}, nil
}

func (e *streamEncoder) EncodeEvent(c *protocol.ConvertContext, ev ir.StreamEvent) ([]any, error) {
	switch ev.Type {
	case ir.StreamEventMessageStart:
		if ev.ID != "" {
			e.id = ev.ID
		}
		if ev.Model != "" {
			e.model = ev.Model
		}
		e.mergeUsage(ev.Usage)
		return nil, nil

	case ir.StreamEventBlockStart:
		if ev.BlockType == ir.ContentTypeToolCall {
			id := ev.ToolCallID
			if id == "" {
				id = ev.ToolItemID
			}
			e.pendingTools[ev.BlockIndex] = &pendingToolCall{
				id:        id,
				name:      ev.ToolName,
				signature: ev.Signature,
			}
		}
		return nil, nil

	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		return []any{e.makeChunk(ev.CandidateIndex, []Part{{Text: ev.Text, Thought: true}}, "")}, nil

	case ir.StreamEventSignatureDelta:
		if ev.Signature == "" {
			return nil, nil
		}
		return []any{e.makeChunk(ev.CandidateIndex, []Part{{Thought: true, ThoughtSignature: ev.Signature}}, "")}, nil

	case ir.StreamEventTextDelta, ir.StreamEventRefusalDelta:
		if ev.Text == "" {
			return nil, nil
		}
		return []any{e.makeChunk(ev.CandidateIndex, []Part{{Text: ev.Text}}, "")}, nil

	case ir.StreamEventToolCallDelta:
		pt, ok := e.pendingTools[ev.BlockIndex]
		if !ok {
			pt = &pendingToolCall{id: ev.ToolCallID, name: ev.ToolName}
			e.pendingTools[ev.BlockIndex] = pt
		}
		pt.args.WriteString(ev.ToolArgs)
		return nil, nil

	case ir.StreamEventCitationDelta:
		if ev.Citation != nil && ev.Citation.URL != "" {
			e.citations = append(e.citations, *ev.Citation)
		}
		return nil, nil

	case ir.StreamEventMediaDelta:
		if ev.Media == nil || ev.Media.Data == "" {
			return nil, nil
		}
		mt := defaultMIMEForContentType(ev.BlockType, ev.Media)
		return []any{e.makeChunk(ev.CandidateIndex, []Part{{
			InlineData: &Blob{MIMEType: mt, Data: ev.Media.Data, DisplayName: ev.Media.Filename},
		}}, "")}, nil

	case ir.StreamEventBlockStop:
		if pt, ok := e.pendingTools[ev.BlockIndex]; ok {
			delete(e.pendingTools, ev.BlockIndex)
			return []any{e.makeChunk(ev.CandidateIndex, []Part{{
				ThoughtSignature: pt.signature,
				FunctionCall: &FunctionCall{
					ID:   pt.id,
					Name: pt.name,
					Args: normalizeJSONObject(pt.args.String()),
				},
			}}, "")}, nil
		}
		return nil, nil

	case ir.StreamEventUsage:
		e.mergeUsage(ev.Usage)
		return nil, nil

	case ir.StreamEventMessageDelta:
		if ev.StopReason != ir.StopReasonUnknown {
			e.stopReason = ev.StopReason
		}
		e.mergeUsage(ev.Usage)
		return nil, nil

	case ir.StreamEventMessageStop:
		return e.Finalize(c)

	default:
		return nil, nil
	}
}

func (e *streamEncoder) EncodeEventBytes(c *protocol.ConvertContext, ev ir.StreamEvent) ([]protocol.StreamFrame, error) {
	switch ev.Type {
	case ir.StreamEventTextDelta, ir.StreamEventRefusalDelta:
		if ev.Text == "" {
			return nil, nil
		}
		return e.marshalScratchPart(ev.CandidateIndex, Part{Text: ev.Text})
	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		return e.marshalScratchPart(ev.CandidateIndex, Part{Text: ev.Text, Thought: true})
	case ir.StreamEventSignatureDelta:
		if ev.Signature == "" {
			return nil, nil
		}
		return e.marshalScratchPart(ev.CandidateIndex, Part{Thought: true, ThoughtSignature: ev.Signature})
	}

	chunks, err := e.EncodeEvent(c, ev)
	if err != nil {
		return nil, err
	}
	return marshalChunks(chunks)
}

func (e *streamEncoder) Finalize(_ *protocol.ConvertContext) ([]any, error) {
	if e.finalized {
		return nil, nil
	}
	e.finalized = true

	var out []any
	for k, pt := range e.pendingTools {
		delete(e.pendingTools, k)
		out = append(out, e.makeChunk(0, []Part{{
			ThoughtSignature: pt.signature,
			FunctionCall: &FunctionCall{
				ID:   pt.id,
				Name: pt.name,
				Args: normalizeJSONObject(pt.args.String()),
			},
		}}, ""))
	}

	final := e.makeChunk(0, nil, mapIRStopReasonToGemini(e.stopReason))
	if e.hasUsage {
		final.UsageMetadata = encodeUsage(&e.usage)
	}
	if len(e.citations) > 0 {
		gm := &GroundingMetadata{}
		for _, cit := range e.citations {
			gm.GroundingChunks = append(gm.GroundingChunks, GroundingChunk{
				Web: &GroundingWeb{URI: cit.URL, Title: cit.Title},
			})
		}
		final.Candidates[0].GroundingMetadata = gm
	}
	out = append(out, final)
	return out, nil
}

func (e *streamEncoder) FinalizeBytes(c *protocol.ConvertContext) ([]protocol.StreamFrame, error) {
	chunks, err := e.Finalize(c)
	if err != nil {
		return nil, err
	}
	return marshalChunks(chunks)
}

func marshalChunks(chunks []any) ([]protocol.StreamFrame, error) {
	if len(chunks) == 0 {
		return nil, nil
	}
	frames := make([]protocol.StreamFrame, 0, len(chunks))
	for _, ch := range chunks {
		b, err := codec.Marshal(ch)
		if err != nil {
			return nil, err
		}
		frames = append(frames, protocol.StreamFrame{Data: b})
	}
	return frames, nil
}
