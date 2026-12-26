package tests

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/gemini"
	"github.com/qwqzy/relayx/protocol/openai"
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

func sampleResponses() map[ir.Protocol]any {
	return map[ir.Protocol]any{
		ir.ProtocolOpenAIChat: &chat.Response{
			ID:      "chatcmpl_1",
			Object:  "chat.completion",
			Created: 1735000000,
			Model:   "gpt-5",
			Choices: []chat.Choice{{
				Index: 0,
				Message: chat.Message{
					Role:             "assistant",
					ReasoningContent: "Checking weather facts.",
					Content:          chat.StringContent("It is 22C and sunny in Tokyo."),
					ToolCalls: []chat.ToolCall{{
						ID:   "call_1",
						Type: "function",
						Function: &chat.FunctionCallBody{
							Name:      "get_weather",
							Arguments: `{"city":"Tokyo"}`,
						},
					}},
				},
				FinishReason: "tool_calls",
			}},
			Usage: &chat.Usage{
				PromptTokens:            100,
				CompletionTokens:        40,
				TotalTokens:             140,
				PromptTokensDetails:     &openai.PromptTokensDetails{CachedTokens: 20},
				CompletionTokensDetails: &openai.CompletionTokensDetails{ReasoningTokens: 15},
			},
		},
		ir.ProtocolOpenAIResponses: &responses.Response{
			ID:        "resp_1",
			Object:    "response",
			CreatedAt: 1735000000,
			Status:    "completed",
			Model:     "gpt-5",
			Output: []responses.OutputItem{
				{
					Type:    "reasoning",
					ID:      "rs_1",
					Status:  "completed",
					Summary: []responses.SummaryText{{Type: "summary_text", Text: "Checking weather facts."}},
				},
				{
					Type:   "message",
					ID:     "msg_1",
					Status: "completed",
					Role:   "assistant",
					Content: []responses.ContentItem{{
						Type: "output_text",
						Text: "It is 22C and sunny in Tokyo.",
					}},
				},
				{
					Type:      "function_call",
					ID:        "fc_1",
					Status:    "completed",
					CallID:    "call_1",
					Name:      "get_weather",
					Arguments: `{"city":"Tokyo"}`,
				},
			},
			Usage: &responses.Usage{
				InputTokens:         100,
				InputTokensDetails:  &openai.InputTokensDetails{CachedTokens: 20},
				OutputTokens:        40,
				OutputTokensDetails: &openai.OutputTokensDetails{ReasoningTokens: 15},
				TotalTokens:         140,
			},
		},
		ir.ProtocolAnthropic: &anthropic.Response{
			ID:    "msg_1",
			Type:  "message",
			Role:  "assistant",
			Model: "claude-sonnet-4-5",
			Content: []anthropic.ContentBlock{
				{Type: "thinking", Thinking: "Checking weather facts.", Signature: "sig_resp_1"},
				{Type: "text", Text: "It is 22C and sunny in Tokyo."},
				{Type: "tool_use", ID: "call_1", Name: "get_weather", Input: json.RawMessage(`{"city":"Tokyo"}`)},
			},
			StopReason: ptr("tool_use"),
			Usage: &anthropic.Usage{
				InputTokens:              70,
				CacheReadInputTokens:     20,
				CacheCreationInputTokens: 10,
				OutputTokens:             40,
				CacheCreation: &anthropic.CacheCreationUsage{
					Ephemeral5mInputTokens: 6,
					Ephemeral1hInputTokens: 4,
				},
			},
		},
		ir.ProtocolGemini: &gemini.Response{
			ResponseID:   "gem_1",
			ModelVersion: "gemini-2.5-pro",
			Candidates: []gemini.Candidate{{
				Index: 0,
				Content: &gemini.Content{
					Role: "model",
					Parts: []gemini.Part{
						{Text: "Checking weather facts.", Thought: true, ThoughtSignature: "sig_resp_1"},
						{Text: "It is 22C and sunny in Tokyo."},
						{
							FunctionCall: &gemini.FunctionCall{
								ID:   "call_1",
								Name: "get_weather",
								Args: json.RawMessage(`{"city":"Tokyo"}`),
							},
						},
					},
				},
				FinishReason: "STOP",
			}},
			UsageMetadata: &gemini.UsageMetadata{
				PromptTokenCount:        100,
				CandidatesTokenCount:    25,
				ThoughtsTokenCount:      15,
				CachedContentTokenCount: 20,
				TotalTokenCount:         140,
			},
		},
	}
}

func TestResponseFullMatrix(t *testing.T) {
	ctx := context.Background()
	samples := sampleResponses()

	for _, from := range allProtocols {
		for _, to := range allProtocols {
			t.Run(string(from)+"_to_"+string(to), func(t *testing.T) {
				res, err := relayx.ConvertResponse(ctx, from, to, samples[from], nil)
				if err != nil {
					t.Fatalf("ConvertResponse(%s -> %s) failed: %v", from, to, err)
				}
				if res.Usage == nil || res.Usage.InputTokens != 100 || res.Usage.OutputTokens != 40 {
					t.Fatalf("unexpected canonical usage for %s -> %s: %+v", from, to, res.Usage)
				}

				// Round-trip verify via bytes API.
				raw, err := json.Marshal(res.Value)
				if err != nil {
					t.Fatalf("marshal target response: %v", err)
				}
				back, err := relayx.ConvertResponseBytes(ctx, to, from, raw, nil)
				if err != nil {
					t.Fatalf("round-trip ConvertResponseBytes(%s -> %s): %v", to, from, err)
				}
				cand := back.IR.PrimaryCandidate()
				if cand == nil {
					t.Fatalf("expected non-nil primary candidate")
				}

				hasText, hasTool, hasThink := false, false, false
				for _, p := range cand.Content {
					switch p.Type {
					case ir.ContentTypeText:
						if strings.Contains(p.Text, "22C and sunny") {
							hasText = true
						}
					case ir.ContentTypeToolCall:
						if p.ToolCall != nil && p.ToolCall.Name == "get_weather" && strings.Contains(p.ToolCall.Arguments, "Tokyo") {
							hasTool = true
						}
					case ir.ContentTypeThinking:
						if p.Thinking != nil && (strings.Contains(p.Thinking.Text, "weather facts") || (len(p.Thinking.Summary) > 0 && strings.Contains(p.Thinking.Summary[0], "weather facts"))) {
							hasThink = true
						}
					}
				}
				if !hasText || !hasTool || !hasThink {
					t.Fatalf("response content lost in %s -> %s: text=%v tool=%v think=%v", from, to, hasText, hasTool, hasThink)
				}
			})
		}
	}
}

func sampleStreamChunks() map[ir.Protocol][]any {
	idx0, idx1, idx2 := 0, 1, 2
	return map[ir.Protocol][]any{
		ir.ProtocolOpenAIChat: {
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{{
					Index: 0,
					Delta: chat.StreamDelta{Role: "assistant", ReasoningContent: ptr("Thinking... ")},
				}},
			},
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{{
					Index: 0,
					Delta: chat.StreamDelta{Content: ptr("Hello ")},
				}},
			},
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{{
					Index: 0,
					Delta: chat.StreamDelta{Content: ptr("Tokyo!")},
				}},
			},
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{{
					Index: 0,
					Delta: chat.StreamDelta{
						ToolCalls: []chat.StreamToolCall{{
							Index:    0,
							ID:       "call_s1",
							Type:     "function",
							Function: &chat.FunctionCallBody{Name: "get_weather", Arguments: `{"city":`},
						}},
					},
				}},
			},
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{{
					Index: 0,
					Delta: chat.StreamDelta{
						ToolCalls: []chat.StreamToolCall{{
							Index:    0,
							Function: &chat.FunctionCallBody{Arguments: `"Tokyo"}`},
						}},
					},
					FinishReason: ptr("tool_calls"),
				}},
			},
			&chat.StreamChunk{
				ID:      "chatcmpl_s1",
				Object:  "chat.completion.chunk",
				Created: 1735000000,
				Model:   "gpt-5",
				Choices: []chat.StreamChoice{},
				Usage:   &chat.Usage{PromptTokens: 50, CompletionTokens: 20, TotalTokens: 70},
			},
		},
		ir.ProtocolOpenAIResponses: {
			&responses.StreamEvent{
				Type: "response.created",
				Response: &responses.Response{
					ID: "resp_s1", Object: "response", CreatedAt: 1735000000, Status: "in_progress", Model: "gpt-5",
				},
			},
			&responses.StreamEvent{
				Type: "response.output_item.added", OutputIndex: 0,
				Item: &responses.OutputItem{Type: "reasoning", ID: "rs_0"},
			},
			&responses.StreamEvent{Type: "response.reasoning_summary_text.delta", OutputIndex: 0, Delta: "Thinking... "},
			&responses.StreamEvent{Type: "response.output_item.done", OutputIndex: 0},
			&responses.StreamEvent{
				Type: "response.output_item.added", OutputIndex: 1,
				Item: &responses.OutputItem{Type: "message", ID: "msg_1", Role: "assistant"},
			},
			&responses.StreamEvent{Type: "response.output_text.delta", OutputIndex: 1, Delta: "Hello "},
			&responses.StreamEvent{Type: "response.output_text.delta", OutputIndex: 1, Delta: "Tokyo!"},
			&responses.StreamEvent{Type: "response.output_item.done", OutputIndex: 1},
			&responses.StreamEvent{
				Type: "response.output_item.added", OutputIndex: 2,
				Item: &responses.OutputItem{Type: "function_call", ID: "fc_2", CallID: "call_s1", Name: "get_weather"},
			},
			&responses.StreamEvent{Type: "response.function_call_arguments.delta", OutputIndex: 2, Delta: `{"city":`},
			&responses.StreamEvent{Type: "response.function_call_arguments.delta", OutputIndex: 2, Delta: `"Tokyo"}`},
			&responses.StreamEvent{Type: "response.output_item.done", OutputIndex: 2},
			&responses.StreamEvent{
				Type: "response.completed",
				Response: &responses.Response{
					ID: "resp_s1", Status: "completed", Model: "gpt-5",
					Usage: &responses.Usage{InputTokens: 50, OutputTokens: 20, TotalTokens: 70},
				},
			},
		},
		ir.ProtocolAnthropic: {
			&anthropic.StreamEvent{
				Type: "message_start",
				Message: &anthropic.Response{
					ID: "msg_s1", Type: "message", Role: "assistant", Model: "claude-sonnet-4-5",
					Usage: &anthropic.Usage{InputTokens: 50},
				},
			},
			&anthropic.StreamEvent{Type: "content_block_start", Index: &idx0, ContentBlock: &anthropic.ContentBlock{Type: "thinking"}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx0, Delta: &anthropic.StreamDelta{Type: "thinking_delta", Thinking: "Thinking... "}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx0, Delta: &anthropic.StreamDelta{Type: "signature_delta", Signature: "sig_stream"}},
			&anthropic.StreamEvent{Type: "content_block_stop", Index: &idx0},
			&anthropic.StreamEvent{Type: "content_block_start", Index: &idx1, ContentBlock: &anthropic.ContentBlock{Type: "text"}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx1, Delta: &anthropic.StreamDelta{Type: "text_delta", Text: "Hello "}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx1, Delta: &anthropic.StreamDelta{Type: "text_delta", Text: "Tokyo!"}},
			&anthropic.StreamEvent{Type: "content_block_stop", Index: &idx1},
			&anthropic.StreamEvent{Type: "content_block_start", Index: &idx2, ContentBlock: &anthropic.ContentBlock{Type: "tool_use", ID: "call_s1", Name: "get_weather"}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx2, Delta: &anthropic.StreamDelta{Type: "input_json_delta", PartialJSON: `{"city":`}},
			&anthropic.StreamEvent{Type: "content_block_delta", Index: &idx2, Delta: &anthropic.StreamDelta{Type: "input_json_delta", PartialJSON: `"Tokyo"}`}},
			&anthropic.StreamEvent{Type: "content_block_stop", Index: &idx2},
			&anthropic.StreamEvent{Type: "message_delta", Delta: &anthropic.StreamDelta{StopReason: ptr("tool_use")}, Usage: &anthropic.Usage{OutputTokens: 20}},
			&anthropic.StreamEvent{Type: "message_stop"},
		},
		ir.ProtocolGemini: {
			&gemini.StreamChunk{
				ResponseID:   "gem_s1",
				ModelVersion: "gemini-2.5-pro",
				Candidates: []gemini.Candidate{{
					Index:   0,
					Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{Text: "Thinking... ", Thought: true}}},
				}},
			},
			&gemini.StreamChunk{
				ResponseID:   "gem_s1",
				ModelVersion: "gemini-2.5-pro",
				Candidates: []gemini.Candidate{{
					Index:   0,
					Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{Text: "Hello "}}},
				}},
			},
			&gemini.StreamChunk{
				ResponseID:   "gem_s1",
				ModelVersion: "gemini-2.5-pro",
				Candidates: []gemini.Candidate{{
					Index:   0,
					Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{Text: "Tokyo!"}}},
				}},
			},
			&gemini.StreamChunk{
				ResponseID:   "gem_s1",
				ModelVersion: "gemini-2.5-pro",
				Candidates: []gemini.Candidate{{
					Index: 0,
					Content: &gemini.Content{Role: "model", Parts: []gemini.Part{{
						FunctionCall: &gemini.FunctionCall{
							ID:   "call_s1",
							Name: "get_weather",
							Args: json.RawMessage(`{"city":"Tokyo"}`),
						},
					}}},
					FinishReason: "STOP",
				}},
				UsageMetadata: &gemini.UsageMetadata{PromptTokenCount: 50, CandidatesTokenCount: 20, TotalTokenCount: 70},
			},
		},
	}
}

func TestStreamFullMatrix(t *testing.T) {
	ctx := context.Background()
	streams := sampleStreamChunks()

	for _, from := range allProtocols {
		for _, to := range allProtocols {
			t.Run(string(from)+"_to_"+string(to), func(t *testing.T) {
				conv, err := relayx.NewStreamConverter(from, to, &relayx.Options{
					StreamID:           "stream_test_1",
					StreamModel:        "target-model",
					StreamIncludeUsage: true,
					EmitSequenceNumber: true,
				})
				if err != nil {
					t.Fatalf("NewStreamConverter(%s -> %s): %v", from, to, err)
				}
				defer conv.Close()

				var frames []relayx.StreamFrame
				for _, ch := range streams[from] {
					raw, err := json.Marshal(ch)
					if err != nil {
						t.Fatalf("marshal input chunk: %v", err)
					}
					out, err := conv.PushBytes(ctx, raw)
					if err != nil {
						t.Fatalf("PushBytes(%s -> %s): %v", from, to, err)
					}
					frames = append(frames, out...)
				}
				tail, err := conv.FinalizeBytes(ctx)
				if err != nil {
					t.Fatalf("FinalizeBytes(%s -> %s): %v", from, to, err)
				}
				frames = append(frames, tail...)

				if len(frames) == 0 {
					t.Fatalf("expected non-empty output frames for %s -> %s", from, to)
				}

				usage := conv.Usage()
				if usage == nil || usage.InputTokens != 50 || usage.OutputTokens != 20 {
					t.Fatalf("unexpected accumulated stream usage for %s -> %s: %+v", from, to, usage)
				}

				// Decode the produced target frames back to verify full semantic fidelity (thinking + text + tool call + usage).
				backConv, err := relayx.NewStreamConverter(to, ir.ProtocolOpenAIChat, &relayx.Options{StreamIncludeUsage: true})
				if err != nil {
					t.Fatalf("back NewStreamConverter: %v", err)
				}
				defer backConv.Close()
				var reText, reThink, reArgs strings.Builder
				var reToolName string
				for _, f := range frames {
					chunks, err := backConv.PushBytes(ctx, f.Data)
					if err != nil {
						t.Fatalf("decode emitted %s frame failed: %v (data=%s)", to, err, string(f.Data))
					}
					for _, cf := range chunks {
						var sc chat.StreamChunk
						if err := json.Unmarshal(cf.Data, &sc); err != nil {
							t.Fatalf("unmarshal back chat chunk: %v", err)
						}
						for _, ch := range sc.Choices {
							if ch.Delta.Content != nil {
								reText.WriteString(*ch.Delta.Content)
							}
							if ch.Delta.ReasoningContent != nil {
								reThink.WriteString(*ch.Delta.ReasoningContent)
							}
							for _, tc := range ch.Delta.ToolCalls {
								if tc.Function != nil {
									if tc.Function.Name != "" {
										reToolName = tc.Function.Name
									}
									reArgs.WriteString(tc.Function.Arguments)
								}
							}
						}
					}
				}
				if _, err := backConv.FinalizeBytes(ctx); err != nil {
					t.Fatalf("back FinalizeBytes: %v", err)
				}

				if reText.String() != "Hello Tokyo!" {
					t.Fatalf("%s -> %s text mismatch: got %q", from, to, reText.String())
				}
				if !strings.Contains(reThink.String(), "Thinking") {
					t.Fatalf("%s -> %s thinking lost: got %q", from, to, reThink.String())
				}
				if reToolName != "get_weather" || !strings.Contains(reArgs.String(), "Tokyo") {
					t.Fatalf("%s -> %s tool call mismatch: name=%q args=%q", from, to, reToolName, reArgs.String())
				}
			})
		}
	}
}
