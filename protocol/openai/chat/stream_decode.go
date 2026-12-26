package chat

import (
	"fmt"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
	"github.com/qwqzy/relayx/protocol/openai"
)

type streamDecoder struct {
	opts       *protocol.Options
	started    bool
	finished   bool
	nextBlock  int
	textBlock  int // -1 if not open
	thinkBlock int // -1 if not open
	toolBlocks map[int]int // chat tool_call index -> canonical block index
	chunk      StreamChunk
	eventBuf   []ir.StreamEvent
}

var streamDecoderPool = sync.Pool{
	New: func() any {
		return &streamDecoder{
			textBlock:  -1,
			thinkBlock: -1,
			toolBlocks: make(map[int]int, 4),
			eventBuf:   make([]ir.StreamEvent, 0, 8),
		}
	},
}

func (a *Adapter) NewStreamDecoder(opts *protocol.Options) protocol.StreamDecoder {
	d := streamDecoderPool.Get().(*streamDecoder)
	d.opts = opts
	d.started = false
	d.finished = false
	d.nextBlock = 0
	d.textBlock = -1
	d.thinkBlock = -1
	clear(d.toolBlocks)
	return d
}

func (d *streamDecoder) Release() {
	d.opts = nil
	d.chunk = StreamChunk{}
	clear(d.toolBlocks)
	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]
	streamDecoderPool.Put(d)
}

func (d *streamDecoder) DecodeChunkBytes(c *protocol.ConvertContext, data []byte) ([]ir.StreamEvent, error) {
	d.chunk = StreamChunk{}
	if err := codec.Unmarshal(data, &d.chunk); err != nil {
		return nil, fmt.Errorf("openai/chat: unmarshal stream chunk: %w", err)
	}
	return d.DecodeChunk(c, &d.chunk)
}

func (d *streamDecoder) DecodeChunk(_ *protocol.ConvertContext, v any) ([]ir.StreamEvent, error) {
	chunk, ok := v.(*StreamChunk)
	if !ok || chunk == nil {
		return nil, fmt.Errorf("openai/chat: expected *chat.StreamChunk, got %T", v)
	}

	clear(d.eventBuf)
	events := d.eventBuf[:0]

	if !d.started {
		d.started = true
		events = append(events, ir.StreamEvent{
			Type:        ir.StreamEventMessageStart,
			ID:          chunk.ID,
			Model:       chunk.Model,
			CreatedAt:   chunk.Created,
			ServiceTier: chunk.ServiceTier,
		})
	}

	if len(chunk.Error) > 0 {
		events = append(events, ir.StreamEvent{
			Type:  ir.StreamEventError,
			Error: &ir.StreamError{Message: string(chunk.Error)},
		})
	}

	for _, ch := range chunk.Choices {
		delta := ch.Delta

		if delta.ReasoningContent != nil && *delta.ReasoningContent != "" {
			if d.thinkBlock < 0 {
				d.thinkBlock = d.nextBlock
				d.nextBlock++
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStart,
					CandidateIndex: ch.Index,
					BlockIndex:     d.thinkBlock,
					BlockType:      ir.ContentTypeThinking,
				})
			}
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventThinkingDelta,
				CandidateIndex: ch.Index,
				BlockIndex:     d.thinkBlock,
				Text:           *delta.ReasoningContent,
			})
		}

		if delta.Content != nil && *delta.Content != "" {
			if d.thinkBlock >= 0 {
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStop,
					CandidateIndex: ch.Index,
					BlockIndex:     d.thinkBlock,
					BlockType:      ir.ContentTypeThinking,
				})
				d.thinkBlock = -1
			}
			if d.textBlock < 0 {
				d.textBlock = d.nextBlock
				d.nextBlock++
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStart,
					CandidateIndex: ch.Index,
					BlockIndex:     d.textBlock,
					BlockType:      ir.ContentTypeText,
				})
			}
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventTextDelta,
				CandidateIndex: ch.Index,
				BlockIndex:     d.textBlock,
				Text:           *delta.Content,
			})
		}

		if delta.Refusal != nil && *delta.Refusal != "" {
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventRefusalDelta,
				CandidateIndex: ch.Index,
				Text:           *delta.Refusal,
			})
		}

		if delta.Audio != nil && (delta.Audio.Data != "" || delta.Audio.Transcript != "" || delta.Audio.ID != "") {
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventMediaDelta,
				CandidateIndex: ch.Index,
				BlockType:      ir.ContentTypeAudio,
				Media: &ir.MediaSource{
					Type:            ir.MediaSourceBase64,
					MediaType:       "audio/wav",
					Format:          "wav",
					Data:            delta.Audio.Data,
					AudioID:         delta.Audio.ID,
					AudioTranscript: delta.Audio.Transcript,
					AudioExpiresAt:  delta.Audio.ExpiresAt,
				},
			})
		}

		for _, cit := range decodeAnnotations(delta.Annotations) {
			cp := cit
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventCitationDelta,
				CandidateIndex: ch.Index,
				BlockIndex:     max(d.textBlock, 0),
				Citation:       &cp,
			})
		}

		for _, tc := range delta.ToolCalls {
			if d.thinkBlock >= 0 {
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStop,
					CandidateIndex: ch.Index,
					BlockIndex:     d.thinkBlock,
					BlockType:      ir.ContentTypeThinking,
				})
				d.thinkBlock = -1
			}
			if d.textBlock >= 0 {
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStop,
					CandidateIndex: ch.Index,
					BlockIndex:     d.textBlock,
					BlockType:      ir.ContentTypeText,
				})
				d.textBlock = -1
			}

			blockIdx, exists := d.toolBlocks[tc.Index]
			if !exists {
				blockIdx = d.nextBlock
				d.nextBlock++
				d.toolBlocks[tc.Index] = blockIdx
				name := ""
				isCustom := tc.Type == "custom" || tc.Custom != nil
				if tc.Function != nil {
					name = tc.Function.Name
				} else if tc.Custom != nil {
					name = tc.Custom.Name
				}
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventBlockStart,
					CandidateIndex: ch.Index,
					BlockIndex:     blockIdx,
					BlockType:      ir.ContentTypeToolCall,
					ToolCallID:     tc.ID,
					ToolName:       name,
					ToolIsCustom:   isCustom,
				})
			}

			args := ""
			if tc.Function != nil {
				args = tc.Function.Arguments
			} else if tc.Custom != nil {
				args = tc.Custom.Input
			}
			if args != "" {
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventToolCallDelta,
					CandidateIndex: ch.Index,
					BlockIndex:     blockIdx,
					ToolCallID:     tc.ID,
					ToolArgs:       args,
				})
			}
		}

		if ch.FinishReason != nil && *ch.FinishReason != "" {
			events = d.closeOpenBlocks(ch.Index, events)
			stop := openai.MapChatFinishReasonToIR(*ch.FinishReason)
			if stop == ir.StopReasonUnknown {
				stop = ir.StopReasonEndTurn
			}
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventMessageDelta,
				CandidateIndex: ch.Index,
				StopReason:     stop,
			})
			d.finished = true
		}
	}

	if chunk.Usage != nil {
		events = append(events, ir.StreamEvent{
			Type:  ir.StreamEventUsage,
			Usage: decodeUsage(chunk.Usage),
		})
	}

	d.eventBuf = events
	return events, nil
}

func (d *streamDecoder) Finalize(_ *protocol.ConvertContext) ([]ir.StreamEvent, error) {
	clear(d.eventBuf)
	events := d.eventBuf[:0]
	events = d.closeOpenBlocks(0, events)
	if !d.finished && d.started {
		events = append(events, ir.StreamEvent{
			Type:       ir.StreamEventMessageDelta,
			StopReason: ir.StopReasonEndTurn,
		})
		d.finished = true
	}
	if d.started {
		events = append(events, ir.StreamEvent{Type: ir.StreamEventMessageStop})
	}
	d.eventBuf = events
	return events, nil
}

func (d *streamDecoder) closeOpenBlocks(candidateIdx int, events []ir.StreamEvent) []ir.StreamEvent {
	if d.thinkBlock >= 0 {
		events = append(events, ir.StreamEvent{
			Type:           ir.StreamEventBlockStop,
			CandidateIndex: candidateIdx,
			BlockIndex:     d.thinkBlock,
			BlockType:      ir.ContentTypeThinking,
		})
		d.thinkBlock = -1
	}
	if d.textBlock >= 0 {
		events = append(events, ir.StreamEvent{
			Type:           ir.StreamEventBlockStop,
			CandidateIndex: candidateIdx,
			BlockIndex:     d.textBlock,
			BlockType:      ir.ContentTypeText,
		})
		d.textBlock = -1
	}
	if len(d.toolBlocks) > 0 {
		for k, blockIdx := range d.toolBlocks {
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventBlockStop,
				CandidateIndex: candidateIdx,
				BlockIndex:     blockIdx,
				BlockType:      ir.ContentTypeToolCall,
			})
			delete(d.toolBlocks, k)
		}
	}
	return events
}
