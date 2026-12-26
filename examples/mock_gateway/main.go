package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/gemini"
	"github.com/qwqzy/relayx/protocol/openai"
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	flag.Parse()

	mux := http.NewServeMux()
	mux.HandleFunc("/", handleGateway)

	log.Printf("[mock_gateway] listening on http://%s", *addr)
	log.Printf("[mock_gateway] routes: /v1/chat/completions | /v1/responses | /v1/messages | /v1beta/models/{model}:generateContent | :streamGenerateContent")
	if err := http.ListenAndServe(*addr, mux); err != nil {
		log.Fatal(err)
	}
}

func handleGateway(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == "/health" {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	fromProto, pathModel, pathStream, ok := detectRoute(r.URL.Path)
	if !ok {
		http.Error(w, "unknown protocol endpoint: "+r.URL.Path, http.StatusNotFound)
		return
	}

	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read body failed: "+err.Error(), http.StatusBadRequest)
		return
	}

	upstreamProto := pickUpstreamProtocol(fromProto, r.Header.Get("X-Mock-Upstream"))

	// 1. Convert incoming client request -> simulated upstream protocol via RelayX.
	reqRes, err := relayx.ConvertRequestBytes(r.Context(), fromProto, upstreamProto, body, &relayx.Options{
		Model: pathModel,
	})
	if err != nil {
		log.Printf("[ERR] ConvertRequestBytes(%s -> %s): %v", fromProto, upstreamProto, err)
		http.Error(w, "convert request failed: "+err.Error(), http.StatusBadRequest)
		return
	}

	isStream := pathStream || reqRes.IR.Stream
	model := reqRes.IR.Model
	if model == "" {
		model = pathModel
	}
	if model == "" {
		model = "relayx-mock-model"
	}

	log.Printf("[REQ] %s %s | client=%s -> upstream=%s | model=%s stream=%v tools=%d messages=%d diags=%d",
		r.Method, r.URL.Path, fromProto, upstreamProto, model, isStream, len(reqRes.IR.Tools), len(reqRes.IR.Messages), len(reqRes.Diagnostics))

	// Summarize what arrived in the converted IR so the SDK client can assert round-trip fidelity.
	replyText, wantTool := buildMockReply(reqRes.IR, fromProto, upstreamProto)

	if isStream {
		handleStream(r.Context(), w, fromProto, upstreamProto, model, replyText, wantTool, reqRes.ToolState)
		return
	}
	handleNonStream(r.Context(), w, fromProto, upstreamProto, model, replyText, wantTool, reqRes.ToolState)
}

func detectRoute(path string) (proto ir.Protocol, model string, stream bool, ok bool) {
	switch {
	case strings.HasSuffix(path, "/chat/completions"):
		return ir.ProtocolOpenAIChat, "", false, true
	case strings.HasSuffix(path, "/responses"):
		return ir.ProtocolOpenAIResponses, "", false, true
	case strings.HasSuffix(path, "/messages"):
		return ir.ProtocolAnthropic, "", false, true
	case strings.Contains(path, "/models/") && (strings.Contains(path, ":generateContent") || strings.Contains(path, ":streamGenerateContent")):
		// e.g. /v1beta/models/gemini-2.5-flash:generateContent
		idx := strings.Index(path, "/models/")
		rest := path[idx+len("/models/"):]
		if m, action, found := strings.Cut(rest, ":"); found {
			return ir.ProtocolGemini, m, action == "streamGenerateContent", true
		}
	}
	return "", "", false, false
}

func pickUpstreamProtocol(from ir.Protocol, header string) ir.Protocol {
	if p := ir.Protocol(strings.TrimSpace(header)); p.Valid() {
		return p
	}
	// Default: pick a DIFFERENT upstream protocol so every call exercises real cross-protocol conversion.
	switch from {
	case ir.ProtocolOpenAIChat:
		return ir.ProtocolAnthropic
	case ir.ProtocolOpenAIResponses:
		return ir.ProtocolAnthropic
	case ir.ProtocolAnthropic:
		return ir.ProtocolGemini
	case ir.ProtocolGemini:
		return ir.ProtocolAnthropic
	default:
		return ir.ProtocolOpenAIChat
	}
}

func buildMockReply(req *ir.Request, from, upstream ir.Protocol) (text string, toolToCall *ir.Tool) {
	var userText string
	var mediaCount int
	var hasToolResult bool
	for _, m := range req.Messages {
		for _, p := range m.Content {
			switch p.Type {
			case ir.ContentTypeText:
				if m.Role == ir.RoleUser {
					userText = p.Text
				}
			case ir.ContentTypeImage, ir.ContentTypeFile, ir.ContentTypeAudio, ir.ContentTypeVideo:
				mediaCount++
			case ir.ContentTypeToolResult:
				hasToolResult = true
			}
		}
	}

	// If tools are declared and no tool_result has been returned yet, trigger the first function tool.
	if !hasToolResult {
		for i := range req.Tools {
			if req.Tools[i].Kind == ir.ToolKindFunction {
				t := req.Tools[i]
				return fmt.Sprintf("Calling tool %s via %s->%s", t.Name, from, upstream), &t
			}
		}
	}

	return fmt.Sprintf("[relayx %s->%s] echo=%q media=%d", from, upstream, userText, mediaCount), nil
}

func handleNonStream(ctx context.Context, w http.ResponseWriter, clientProto, upstreamProto ir.Protocol, model, replyText string, tool *ir.Tool, toolState *ir.ToolSessionState) {
	upstreamBytes, err := buildMockUpstreamResponse(upstreamProto, model, replyText, tool)
	if err != nil {
		http.Error(w, "build mock upstream failed: "+err.Error(), http.StatusInternalServerError)
		return
	}

	respRes, err := relayx.ConvertResponseBytes(ctx, upstreamProto, clientProto, upstreamBytes, &relayx.Options{
		Model:     model,
		ToolState: toolState,
	})
	if err != nil {
		log.Printf("[ERR] ConvertResponseBytes(%s -> %s): %v", upstreamProto, clientProto, err)
		http.Error(w, "convert response failed: "+err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-RelayX-From", string(clientProto))
	w.Header().Set("X-RelayX-Upstream", string(upstreamProto))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(respRes.Data)
}

func handleStream(ctx context.Context, w http.ResponseWriter, clientProto, upstreamProto ir.Protocol, model, replyText string, tool *ir.Tool, toolState *ir.ToolSessionState) {
	upstreamChunks, err := buildMockUpstreamStream(upstreamProto, model, replyText, tool)
	if err != nil {
		http.Error(w, "build mock upstream stream failed: "+err.Error(), http.StatusInternalServerError)
		return
	}

	conv, err := relayx.NewStreamConverter(upstreamProto, clientProto, &relayx.Options{
		StreamID:           fmt.Sprintf("relayx_%d", time.Now().UnixNano()),
		StreamModel:        model,
		StreamCreatedAt:    time.Now().Unix(),
		StreamIncludeUsage: true,
		EmitSequenceNumber: true,
		ToolState:          toolState,
	})
	if err != nil {
		http.Error(w, "init stream converter failed: "+err.Error(), http.StatusInternalServerError)
		return
	}
	defer conv.Close()

	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-RelayX-From", string(clientProto))
	w.Header().Set("X-RelayX-Upstream", string(upstreamProto))
	w.WriteHeader(http.StatusOK)

	flusher, _ := w.(http.Flusher)
	writeFrames := func(frames []relayx.StreamFrame) {
		for _, f := range frames {
			if f.Event != "" {
				_, _ = fmt.Fprintf(w, "event: %s\n", f.Event)
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", string(f.Data))
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	for _, chunk := range upstreamChunks {
		frames, err := conv.PushBytes(ctx, chunk)
		if err != nil {
			log.Printf("[ERR] PushBytes(%s -> %s): %v", upstreamProto, clientProto, err)
			return
		}
		writeFrames(frames)
	}
	tail, err := conv.FinalizeBytes(ctx)
	if err != nil {
		log.Printf("[ERR] FinalizeBytes(%s -> %s): %v", upstreamProto, clientProto, err)
		return
	}
	writeFrames(tail)

	if clientProto == ir.ProtocolOpenAIChat {
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}
}

func mockToolArgs(tool *ir.Tool) string {
	// Return a valid JSON object matching simple schemas like {"city": "..."} or fallback {"query":"demo"}.
	if len(tool.Parameters) > 0 {
		var schema struct {
			Properties map[string]struct {
				Type string `json:"type"`
			} `json:"properties"`
		}
		if json.Unmarshal(tool.Parameters, &schema) == nil && len(schema.Properties) > 0 {
			m := make(map[string]any, len(schema.Properties))
			for k, prop := range schema.Properties {
				switch prop.Type {
				case "integer", "number":
					m[k] = 42
				case "boolean":
					m[k] = true
				default:
					m[k] = "Tokyo"
				}
			}
			if b, err := json.Marshal(m); err == nil {
				return string(b)
			}
		}
	}
	return `{"city":"Tokyo"}`
}

func buildMockUpstreamResponse(proto ir.Protocol, model, text string, tool *ir.Tool) ([]byte, error) {
	now := time.Now().Unix()
	switch proto {
	case ir.ProtocolOpenAIChat:
		msg := chat.Message{
			Role:    "assistant",
			Content: chat.StringContent(text),
		}
		finish := "stop"
		if tool != nil {
			finish = "tool_calls"
			msg.ToolCalls = []chat.ToolCall{{
				ID:   "call_mock_1",
				Type: "function",
				Function: &chat.FunctionCallBody{
					Name:      tool.Name,
					Arguments: mockToolArgs(tool),
				},
			}}
		}
		return json.Marshal(&chat.Response{
			ID:      "chatcmpl_mock_1",
			Object:  "chat.completion",
			Created: now,
			Model:   model,
			Choices: []chat.Choice{{Index: 0, Message: msg, FinishReason: finish}},
			Usage: &chat.Usage{
				PromptTokens:        32,
				CompletionTokens:    16,
				TotalTokens:         48,
				PromptTokensDetails: &openai.PromptTokensDetails{CachedTokens: 8},
			},
		})

	case ir.ProtocolOpenAIResponses:
		out := []responses.OutputItem{{
			Type:    "message",
			ID:      "msg_mock_1",
			Status:  "completed",
			Role:    "assistant",
			Content: []responses.ContentItem{{Type: "output_text", Text: text}},
		}}
		if tool != nil {
			out = append(out, responses.OutputItem{
				Type:      "function_call",
				ID:        "fc_mock_1",
				Status:    "completed",
				CallID:    "call_mock_1",
				Name:      tool.Name,
				Arguments: mockToolArgs(tool),
			})
		}
		return json.Marshal(&responses.Response{
			ID:        "resp_mock_1",
			Object:    "response",
			CreatedAt: now,
			Status:    "completed",
			Model:     model,
			Output:    out,
			Usage: &responses.Usage{
				InputTokens:        32,
				InputTokensDetails: &openai.InputTokensDetails{CachedTokens: 8},
				OutputTokens:       16,
				TotalTokens:        48,
			},
		})

	case ir.ProtocolAnthropic:
		blocks := []anthropic.ContentBlock{{Type: "text", Text: text}}
		sr := "end_turn"
		if tool != nil {
			sr = "tool_use"
			blocks = append(blocks, anthropic.ContentBlock{
				Type:  "tool_use",
				ID:    "call_mock_1",
				Name:  tool.Name,
				Input: json.RawMessage(mockToolArgs(tool)),
			})
		}
		return json.Marshal(&anthropic.Response{
			ID:         "msg_mock_1",
			Type:       "message",
			Role:       "assistant",
			Model:      model,
			Content:    blocks,
			StopReason: &sr,
			Usage: &anthropic.Usage{
				InputTokens:          24,
				CacheReadInputTokens: 8,
				OutputTokens:         16,
			},
		})

	case ir.ProtocolGemini:
		parts := []gemini.Part{{Text: text}}
		if tool != nil {
			parts = append(parts, gemini.Part{
				FunctionCall: &gemini.FunctionCall{
					ID:   "call_mock_1",
					Name: tool.Name,
					Args: json.RawMessage(mockToolArgs(tool)),
				},
			})
		}
		return json.Marshal(&gemini.Response{
			ResponseID:   "gem_mock_1",
			ModelVersion: model,
			Candidates: []gemini.Candidate{{
				Index:        0,
				Content:      &gemini.Content{Role: "model", Parts: parts},
				FinishReason: "STOP",
			}},
			UsageMetadata: &gemini.UsageMetadata{
				PromptTokenCount:        32,
				CandidatesTokenCount:    16,
				CachedContentTokenCount: 8,
				TotalTokenCount:         48,
			},
		})
	}
	return nil, fmt.Errorf("unsupported mock upstream protocol %q", proto)
}

func splitTwo(s string) (string, string) {
	if len(s) <= 1 {
		return s, ""
	}
	mid := len(s) / 2
	return s[:mid], s[mid:]
}

func buildMockUpstreamStream(proto ir.Protocol, model, text string, tool *ir.Tool) ([][]byte, error) {
	p1, p2 := splitTwo(text)
	now := time.Now().Unix()

	marshalAll := func(items ...any) ([][]byte, error) {
		out := make([][]byte, 0, len(items))
		for _, it := range items {
			b, err := json.Marshal(it)
			if err != nil {
				return nil, err
			}
			out = append(out, b)
		}
		return out, nil
	}

	switch proto {
	case ir.ProtocolOpenAIChat:
		finish := "stop"
		items := []any{
			&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{{Index: 0, Delta: chat.StreamDelta{Role: "assistant", Content: &p1}}}},
			&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{{Index: 0, Delta: chat.StreamDelta{Content: &p2}}}},
		}
		if tool != nil {
			finish = "tool_calls"
			a1, a2 := splitTwo(mockToolArgs(tool))
			items = append(items,
				&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{{Index: 0, Delta: chat.StreamDelta{ToolCalls: []chat.StreamToolCall{{Index: 0, ID: "call_mock_1", Type: "function", Function: &chat.FunctionCallBody{Name: tool.Name, Arguments: a1}}}}}}},
				&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{{Index: 0, Delta: chat.StreamDelta{ToolCalls: []chat.StreamToolCall{{Index: 0, Function: &chat.FunctionCallBody{Arguments: a2}}}}}}},
			)
		}
		items = append(items,
			&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{{Index: 0, FinishReason: &finish}}},
			&chat.StreamChunk{ID: "chatcmpl_s1", Object: "chat.completion.chunk", Created: now, Model: model, Choices: []chat.StreamChoice{}, Usage: &chat.Usage{PromptTokens: 32, CompletionTokens: 16, TotalTokens: 48}},
		)
		return marshalAll(items...)

	case ir.ProtocolOpenAIResponses:
		items := []any{
			&responses.StreamEvent{Type: "response.created", Response: &responses.Response{ID: "resp_s1", Object: "response", CreatedAt: now, Status: "in_progress", Model: model}},
			&responses.StreamEvent{Type: "response.output_item.added", OutputIndex: 0, Item: &responses.OutputItem{Type: "message", ID: "msg_0", Role: "assistant"}},
			&responses.StreamEvent{Type: "response.output_text.delta", OutputIndex: 0, Delta: p1},
			&responses.StreamEvent{Type: "response.output_text.delta", OutputIndex: 0, Delta: p2},
			&responses.StreamEvent{Type: "response.output_item.done", OutputIndex: 0},
		}
		if tool != nil {
			a1, a2 := splitTwo(mockToolArgs(tool))
			items = append(items,
				&responses.StreamEvent{Type: "response.output_item.added", OutputIndex: 1, Item: &responses.OutputItem{Type: "function_call", ID: "fc_1", CallID: "call_mock_1", Name: tool.Name}},
				&responses.StreamEvent{Type: "response.function_call_arguments.delta", OutputIndex: 1, Delta: a1},
				&responses.StreamEvent{Type: "response.function_call_arguments.delta", OutputIndex: 1, Delta: a2},
				&responses.StreamEvent{Type: "response.output_item.done", OutputIndex: 1},
			)
		}
		items = append(items, &responses.StreamEvent{
			Type: "response.completed",
			Response: &responses.Response{
				ID: "resp_s1", Status: "completed", Model: model,
				Usage: &responses.Usage{InputTokens: 32, OutputTokens: 16, TotalTokens: 48},
			},
		})
		return marshalAll(items...)

	case ir.ProtocolAnthropic:
		idx0, idx1 := 0, 1
		sr := "end_turn"
		items := []any{
			&anthropic.StreamEvent{Type: "message_start", Message: &anthropic.Response{ID: "msg_s1", Type: "message", Role: "assistant", Model: model, Usage: &anthropic.Usage{InputTokens: 32}}},
			&anthropic.StreamEvent{Type: "content_block_start", Index: &idx0, ContentBlock: &anthropic.ContentBlock{Type: "text", Text: ""}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx0, Delta: &anthropic.StreamDelta{Type: "text_delta", Text: p1}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx0, Delta: &anthropic.StreamDelta{Type: "text_delta", Text: p2}},
			&anthropic.StreamEvent{Type: "content_block_stop", Index: &idx0},
		}
		if tool != nil {
			sr = "tool_use"
			a1, a2 := splitTwo(mockToolArgs(tool))
			items = append(items,
				&anthropic.StreamEvent{Type: "content_block_start", Index: &idx1, ContentBlock: &anthropic.ContentBlock{Type: "tool_use", ID: "call_mock_1", Name: tool.Name, Input: json.RawMessage(`{}`)}},
				&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx1, Delta: &anthropic.StreamDelta{Type: "input_json_delta", PartialJSON: a1}},
				&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx1, Delta: &anthropic.StreamDelta{Type: "input_json_delta", PartialJSON: a2}},
				&anthropic.StreamEvent{Type: "content_block_stop", Index: &idx1},
			)
		}
		items = append(items,
			&anthropic.StreamEvent{Type: "message_delta", Delta: &anthropic.StreamDelta{StopReason: &sr}, Usage: &anthropic.Usage{OutputTokens: 16}},
			&anthropic.StreamEvent{Type: "message_stop"},
		)
		return marshalAll(items...)

	case ir.ProtocolGemini:
		items := []any{
			&gemini.StreamChunk{ResponseID: "gem_s1", ModelVersion: model, Candidates: []gemini.Candidate{{Index: 0, Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{Text: p1}}}}}},
			&gemini.StreamChunk{ResponseID: "gem_s1", ModelVersion: model, Candidates: []gemini.Candidate{{Index: 0, Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{Text: p2}}}}}},
		}
		finalParts := []gemini.Part{}
		if tool != nil {
			finalParts = append(finalParts, gemini.Part{
				FunctionCall: &gemini.FunctionCall{
					ID:   "call_mock_1",
					Name: tool.Name,
					Args: json.RawMessage(mockToolArgs(tool)),
				},
			})
		}
		var finalContent *gemini.Content
		if len(finalParts) > 0 {
			finalContent = &gemini.Content{Role: "model", Parts: finalParts}
		}
		items = append(items, &gemini.StreamChunk{
			ResponseID:   "gem_s1",
			ModelVersion: model,
			Candidates: []gemini.Candidate{{
				Index:        0,
				Content:      finalContent,
				FinishReason: "STOP",
			}},
			UsageMetadata: &gemini.UsageMetadata{PromptTokenCount: 32, CandidatesTokenCount: 16, TotalTokenCount: 48},
		})
		return marshalAll(items...)
	}
	return nil, fmt.Errorf("unsupported mock upstream protocol %q", proto)
}
