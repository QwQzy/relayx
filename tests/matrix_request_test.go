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
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

var allProtocols = []ir.Protocol{
	ir.ProtocolOpenAIChat,
	ir.ProtocolOpenAIResponses,
	ir.ProtocolAnthropic,
	ir.ProtocolGemini,
}

func ptr[T any](v T) *T { return &v }

func sampleRequests() map[ir.Protocol]any {
	schema := json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)
	return map[ir.Protocol]any{
		ir.ProtocolOpenAIChat: &chat.Request{
			Model:               "gpt-5",
			MaxCompletionTokens: ptr(2048),
			Temperature:         ptr(0.2),
			ReasoningEffort:     "medium",
			Messages: []chat.Message{
				{Role: "system", Content: chat.StringContent("You are a helpful weather assistant.")},
				{Role: "user", Content: chat.StringContent("What is the weather in Tokyo?")},
				{
					Role: "assistant",
					ToolCalls: []chat.ToolCall{{
						ID:   "call_weather_1",
						Type: "function",
						Function: &chat.FunctionCallBody{
							Name:      "get_weather",
							Arguments: `{"city":"Tokyo"}`,
						},
					}},
				},
				{
					Role:       "tool",
					ToolCallID: "call_weather_1",
					Name:       "get_weather",
					Content:    chat.StringContent(`{"temp_c":22,"condition":"sunny"}`),
				},
			},
			Tools: []chat.Tool{{
				Type: "function",
				Function: &chat.FunctionDef{
					Name:        "get_weather",
					Description: "Get current weather by city",
					Parameters:  schema,
				},
			}},
			WebSearchOptions: &chat.WebSearchOptions{SearchContextSize: "medium"},
			ToolChoice:       json.RawMessage(`"auto"`),
		},
		ir.ProtocolOpenAIResponses: &responses.Request{
			Model:           "gpt-5",
			Instructions:    "You are a helpful weather assistant.",
			MaxOutputTokens: ptr(2048),
			Temperature:     ptr(0.2),
			Reasoning:       &responses.ReasoningConfig{Effort: "medium", Summary: "auto"},
			Input: responses.Input{
				Items: []responses.InputItem{
					{
						Type:    "message",
						Role:    "user",
						Content: responses.StringItemContent("What is the weather in Tokyo?"),
					},
					{
						Type:      "function_call",
						ID:        "fc_1",
						CallID:    "call_weather_1",
						Name:      "get_weather",
						Arguments: `{"city":"Tokyo"}`,
					},
					{
						Type:   "function_call_output",
						CallID: "call_weather_1",
						Output: responses.StringItemContent(`{"temp_c":22,"condition":"sunny"}`),
					},
				},
			},
			Tools: []responses.Tool{
				{
					Type:        "function",
					Name:        "get_weather",
					Description: "Get current weather by city",
					Parameters:  schema,
				},
				{Type: "web_search", SearchContextSize: "medium"},
			},
			ToolChoice: json.RawMessage(`"auto"`),
		},
		ir.ProtocolAnthropic: &anthropic.Request{
			Model:       "claude-sonnet-4-5",
			MaxTokens:   4096,
			Temperature: ptr(0.2),
			System:      anthropic.SystemPrompt{Text: ptr("You are a helpful weather assistant.")},
			Thinking:    &anthropic.ThinkingConfig{Type: "enabled", BudgetTokens: 2048},
			Messages: []anthropic.Message{
				{Role: "user", Content: anthropic.StringContent("What is the weather in Tokyo?")},
				{
					Role: "assistant",
					Content: anthropic.BlocksContent([]anthropic.ContentBlock{
						{Type: "thinking", Thinking: "Let me look up Tokyo.", Signature: "sig_abc123"},
						{Type: "tool_use", ID: "call_weather_1", Name: "get_weather", Input: json.RawMessage(`{"city":"Tokyo"}`)},
					}),
				},
				{
					Role: "user",
					Content: anthropic.BlocksContent([]anthropic.ContentBlock{
						{
							Type:      "tool_result",
							ToolUseID: "call_weather_1",
							Content:   ptr(anthropic.StringContent(`{"temp_c":22,"condition":"sunny"}`)),
						},
					}),
				},
			},
			Tools: []anthropic.Tool{
				{
					Name:        "get_weather",
					Description: "Get current weather by city",
					InputSchema: schema,
				},
				{Type: "web_search_20250305", Name: "web_search"},
			},
			ToolChoice: &anthropic.ToolChoice{Type: "auto"},
		},
		ir.ProtocolGemini: &gemini.Request{
			SystemInstruction: &gemini.Content{
				Parts: []gemini.Part{{Text: "You are a helpful weather assistant."}},
			},
			GenerationConfig: &gemini.GenerationConfig{
				MaxOutputTokens: ptr(2048),
				Temperature:     ptr(0.2),
				ThinkingConfig: &gemini.ThinkingConfig{
					IncludeThoughts: ptr(true),
					ThinkingBudget:  ptr(2048),
				},
			},
			Contents: []gemini.Content{
				{Role: "user", Parts: []gemini.Part{{Text: "What is the weather in Tokyo?"}}},
				{
					Role: "model",
					Parts: []gemini.Part{
						{Text: "Checking Tokyo weather.", Thought: true, ThoughtSignature: "sig_gem_1"},
						{
							ThoughtSignature: "sig_gem_fc",
							FunctionCall: &gemini.FunctionCall{
								ID:   "call_weather_1",
								Name: "get_weather",
								Args: json.RawMessage(`{"city":"Tokyo"}`),
							},
						},
					},
				},
				{
					Role: "user",
					Parts: []gemini.Part{{
						FunctionResponse: &gemini.FunctionResponse{
							ID:       "call_weather_1",
							Name:     "get_weather",
							Response: json.RawMessage(`{"temp_c":22,"condition":"sunny"}`),
						},
					}},
				},
			},
			Tools: []gemini.Tool{
				{
					FunctionDeclarations: []gemini.FunctionDeclaration{{
						Name:                 "get_weather",
						Description:          "Get current weather by city",
						ParametersJSONSchema: schema,
					}},
				},
				{GoogleSearch: json.RawMessage(`{}`)},
			},
			ToolConfig: &gemini.ToolConfig{
				FunctionCallingConfig: &gemini.FunctionCallingConfig{Mode: "AUTO"},
			},
		},
	}
}

func TestRequestFullMatrix(t *testing.T) {
	ctx := context.Background()
	samples := sampleRequests()

	for _, from := range allProtocols {
		for _, to := range allProtocols {
			t.Run(string(from)+"_to_"+string(to), func(t *testing.T) {
				res, err := relayx.ConvertRequest(ctx, from, to, samples[from], &relayx.Options{
					Model: "target-model",
				})
				if err != nil {
					t.Fatalf("ConvertRequest(%s -> %s) failed: %v", from, to, err)
				}
				if res.Value == nil {
					t.Fatalf("expected non-nil converted request value")
				}

				// Round-trip re-decode from target back into IR to verify core semantics survived 100%.
				targetBytes, err := json.Marshal(res.Value)
				if err != nil {
					t.Fatalf("marshal target request failed: %v", err)
				}
				back, err := relayx.ConvertRequestBytes(ctx, to, from, targetBytes, &relayx.Options{
					Model: "origin-model",
				})
				if err != nil {
					t.Fatalf("round-trip ConvertRequestBytes(%s -> %s) failed: %v", to, from, err)
				}

				irBack := back.IR
				if len(irBack.System) == 0 || !strings.Contains(irBack.System[0].Text, "weather assistant") {
					t.Fatalf("system instruction lost in %s -> %s: %+v", from, to, irBack.System)
				}
				if len(irBack.Tools) < 2 {
					t.Fatalf("expected function + web_search tools preserved in %s -> %s, got %+v", from, to, irBack.Tools)
				}
				hasFunc, hasWeb := false, false
				for _, tool := range irBack.Tools {
					if tool.Kind == ir.ToolKindFunction && tool.Name == "get_weather" {
						hasFunc = true
					}
					if tool.Kind == ir.ToolKindWebSearch {
						hasWeb = true
					}
				}
				if !hasFunc || !hasWeb {
					t.Fatalf("tools lost in %s -> %s: hasFunc=%v hasWeb=%v", from, to, hasFunc, hasWeb)
				}

				// Verify user prompt, tool call, and tool result all survived.
				foundPrompt, foundToolCall, foundToolResult := false, false, false
				for _, m := range irBack.Messages {
					for _, p := range m.Content {
						if p.Type == ir.ContentTypeText && strings.Contains(p.Text, "Tokyo") {
							foundPrompt = true
						}
						if p.Type == ir.ContentTypeToolCall && p.ToolCall != nil && p.ToolCall.Name == "get_weather" {
							foundToolCall = true
						}
						if p.Type == ir.ContentTypeToolResult && p.ToolResult != nil {
							foundToolResult = true
						}
					}
				}
				if !foundPrompt || !foundToolCall || !foundToolResult {
					t.Fatalf("conversation turns lost in %s -> %s: prompt=%v toolCall=%v toolResult=%v",
						from, to, foundPrompt, foundToolCall, foundToolResult)
				}
			})
		}
	}
}

func TestAnthropicToGeminiDirectPreservesSignatureAndBudget(t *testing.T) {
	ctx := context.Background()
	samples := sampleRequests()

	// Anthropic -> Gemini goes directly through superset IR (NOT via OpenAI Chat!),
	// so exact thinking budget AND thinking signature survive completely intact.
	res, err := relayx.ConvertRequest(ctx, ir.ProtocolAnthropic, ir.ProtocolGemini, samples[ir.ProtocolAnthropic], nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gemReq := res.Value.(*gemini.Request)
	if gemReq.GenerationConfig == nil || gemReq.GenerationConfig.ThinkingConfig == nil {
		t.Fatalf("expected Gemini ThinkingConfig to be populated")
	}
	if gemReq.GenerationConfig.ThinkingConfig.ThinkingBudget == nil || *gemReq.GenerationConfig.ThinkingConfig.ThinkingBudget != 2048 {
		t.Fatalf("expected exact thinking budget 2048 preserved, got %+v", gemReq.GenerationConfig.ThinkingConfig.ThinkingBudget)
	}

	foundSig := false
	for _, content := range gemReq.Contents {
		for _, p := range content.Parts {
			if p.Thought && p.ThoughtSignature == "sig_abc123" {
				foundSig = true
			}
		}
	}
	if !foundSig {
		t.Fatalf("expected Anthropic thinking signature to survive directly into Gemini part.thoughtSignature")
	}
}

func TestLossPolicyStrictBlocksUnsupportedHostedTool(t *testing.T) {
	ctx := context.Background()
	req := &responses.Request{
		Model: "gpt-5",
		Input: responses.Input{Text: ptr("Find internal docs")},
		Tools: []responses.Tool{{
			Type: "file_search",
			Raw:  json.RawMessage(`{"type":"file_search","vector_store_ids":["vs_1"]}`),
		}},
	}

	_, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic, req, &relayx.Options{
		LossPolicy: ir.LossPolicySafe,
	})
	if err == nil {
		t.Fatalf("expected ConversionLossError under LossPolicySafe when file_search cannot be represented in Anthropic")
	}
	if _, ok := err.(*ir.ConversionLossError); !ok {
		t.Fatalf("expected *ir.ConversionLossError, got %T: %v", err, err)
	}
}
