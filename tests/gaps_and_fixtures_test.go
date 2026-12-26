package tests

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/gemini"
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

func loadFixture(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return data
}

func loadStreamFixture(t *testing.T, name string) [][]byte {
	t.Helper()
	raw := loadFixture(t, name)
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil {
		t.Fatalf("unmarshal stream fixture %s: %v", name, err)
	}
	out := make([][]byte, len(items))
	for i, it := range items {
		out[i] = it
	}
	return out
}

func TestResponsesNamespacedAndCustomToolSessionRoundTrip(t *testing.T) {
	ctx := context.Background()

	// Original Responses request with a namespaced function tool AND a namespaced custom tool.
	origReq := &responses.Request{
		Model: "gpt-5",
		Input: responses.Input{Text: ptr("Fetch customer 42 and run SQL")},
		Tools: []responses.Tool{{
			Type: "namespace",
			Name: "crm",
			Tools: []responses.Tool{
				{
					Type:        "function",
					Name:        "get_customer",
					Description: "Fetch CRM customer",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"customer_id":{"type":"string"}}}`),
				},
				{
					Type:        "custom",
					Name:        "run_query",
					Description: "Run custom DSL query",
					Format:      json.RawMessage(`{"type":"text"}`),
				},
			},
		}},
	}

	// Verify request flattening + response/stream restoration across Chat, Anthropic, and Gemini upstreams.
	upstreams := []ir.Protocol{ir.ProtocolOpenAIChat, ir.ProtocolAnthropic, ir.ProtocolGemini}
	for _, up := range upstreams {
		t.Run("via_"+string(up), func(t *testing.T) {
			reqRes, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, up, origReq, nil)
			if err != nil {
				t.Fatalf("ConvertRequest(responses -> %s): %v", up, err)
			}
			if reqRes.ToolState == nil || len(reqRes.ToolState.Namespaces) != 2 {
				t.Fatalf("expected 2 namespaced tool entries recorded in ToolState, got %+v", reqRes.ToolState)
			}

			// Verify upstream request carries flattened names "crm__get_customer" and "crm__run_query".
			rawReq, _ := json.Marshal(reqRes.Value)
			if !strings.Contains(string(rawReq), `"crm__get_customer"`) || !strings.Contains(string(rawReq), `"crm__run_query"`) {
				t.Fatalf("expected flattened names in %s request: %s", up, string(rawReq))
			}

			// Simulate non-streaming upstream response invoking both flattened tools.
			var upResp any
			switch up {
			case ir.ProtocolOpenAIChat:
				upResp = &chat.Response{
					ID: "cmpl_ns", Object: "chat.completion", Model: "gpt-5",
					Choices: []chat.Choice{{
						Index: 0, FinishReason: "tool_calls",
						Message: chat.Message{
							Role: "assistant",
							ToolCalls: []chat.ToolCall{
								{ID: "call_1", Type: "function", Function: &chat.FunctionCallBody{Name: "crm__get_customer", Arguments: `{"customer_id":"cus_42"}`}},
								{ID: "call_2", Type: "custom", Custom: &chat.CustomCallBody{Name: "crm__run_query", Input: "SELECT 1"}},
							},
						},
					}},
				}
			case ir.ProtocolAnthropic:
				upResp = &anthropic.Response{
					ID: "msg_ns", Type: "message", Role: "assistant", Model: "claude-sonnet-4-5", StopReason: ptr("tool_use"),
					Content: []anthropic.ContentBlock{
						{Type: "tool_use", ID: "call_1", Name: "crm__get_customer", Input: json.RawMessage(`{"customer_id":"cus_42"}`)},
						{Type: "tool_use", ID: "call_2", Name: "crm__run_query", Input: json.RawMessage(`{"input":"SELECT 1"}`)},
					},
				}
			case ir.ProtocolGemini:
				upResp = &gemini.Response{
					ResponseID: "gem_ns", ModelVersion: "gemini-2.5-pro",
					Candidates: []gemini.Candidate{{
						Index: 0, FinishReason: "STOP",
						Content: &gemini.Content{
							Role: "model",
							Parts: []gemini.Part{
								{FunctionCall: &gemini.FunctionCall{ID: "call_1", Name: "crm__get_customer", Args: json.RawMessage(`{"customer_id":"cus_42"}`)}},
								{FunctionCall: &gemini.FunctionCall{ID: "call_2", Name: "crm__run_query", Args: json.RawMessage(`{"input":"SELECT 1"}`)}},
							},
						},
					}},
				}
			}

			respRes, err := relayx.ConvertResponse(ctx, up, ir.ProtocolOpenAIResponses, upResp, &relayx.Options{
				ToolState: reqRes.ToolState,
			})
			if err != nil {
				t.Fatalf("ConvertResponse(%s -> responses): %v", up, err)
			}
			rResp := respRes.Value.(*responses.Response)
			var restoredFunc, restoredCustom bool
			for _, it := range rResp.Output {
				if it.Type == "function_call" && it.Namespace == "crm" && it.Name == "get_customer" {
					restoredFunc = true
				}
				if it.Type == "custom_tool_call" && it.Namespace == "crm" && it.Name == "run_query" {
					restoredCustom = true
				}
			}
			if !restoredFunc || !restoredCustom {
				t.Fatalf("expected restored namespaced function_call & custom_tool_call via %s, got %+v", up, rResp.Output)
			}
		})
	}

	// Verify streaming restoration (Anthropic stream -> Responses stream with ToolState)
	reqRes, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic, origReq, nil)
	if err != nil {
		t.Fatalf("ConvertRequest: %v", err)
	}
	sc, err := relayx.NewStreamConverter(ir.ProtocolAnthropic, ir.ProtocolOpenAIResponses, &relayx.Options{
		ToolState:          reqRes.ToolState,
		EmitSequenceNumber: true,
	})
	if err != nil {
		t.Fatalf("NewStreamConverter: %v", err)
	}
	defer sc.Close()

	idx0 := 0
	chunks := []*anthropic.StreamEvent{
		{Type: "message_start", Message: &anthropic.Response{ID: "msg_1", Model: "claude-sonnet-4-5"}},
		{Type: "content_block_start", Index: &idx0, ContentBlock: &anthropic.ContentBlock{Type: "tool_use", ID: "call_1", Name: "crm__get_customer"}},
		{Type: "content_block_delta", Index: &idx0, Delta: &anthropic.StreamDelta{Type: "input_json_delta", PartialJSON: `{"customer_id":"cus_42"}`}},
		{Type: "content_block_stop", Index: &idx0},
		{Type: "message_delta", Delta: &anthropic.StreamDelta{StopReason: ptr("tool_use")}},
		{Type: "message_stop"},
	}
	var all []relayx.StreamFrame
	for _, ch := range chunks {
		b, _ := json.Marshal(ch)
		fs, err := sc.PushBytes(ctx, b)
		if err != nil {
			t.Fatalf("PushBytes: %v", err)
		}
		all = append(all, fs...)
	}
	tail, _ := sc.FinalizeBytes(ctx)
	all = append(all, tail...)

	var foundRestoredStream bool
	for _, f := range all {
		var ev responses.StreamEvent
		if json.Unmarshal(f.Data, &ev) == nil && ev.Type == "response.output_item.done" && ev.Item != nil {
			if ev.Item.Type == "function_call" && ev.Item.Namespace == "crm" && ev.Item.Name == "get_customer" {
				foundRestoredStream = true
			}
		}
	}
	if !foundRestoredStream {
		t.Fatalf("expected streamed Responses output_item.done to restore namespace=crm name=get_customer")
	}
}

func TestHostedWebSearchStreamFixtures(t *testing.T) {
	ctx := context.Background()

	// 1. Anthropic real-wire web_search stream fixture -> OpenAI Responses stream
	t.Run("anthropic_websearch_to_responses", func(t *testing.T) {
		chunks := loadStreamFixture(t, "anthropic_websearch_stream.json")
		sc, err := relayx.NewStreamConverter(ir.ProtocolAnthropic, ir.ProtocolOpenAIResponses, &relayx.Options{
			EmitSequenceNumber: true,
		})
		if err != nil {
			t.Fatalf("NewStreamConverter: %v", err)
		}
		defer sc.Close()

		var frames []relayx.StreamFrame
		for _, raw := range chunks {
			fs, err := sc.PushBytes(ctx, raw)
			if err != nil {
				t.Fatalf("PushBytes: %v", err)
			}
			frames = append(frames, fs...)
		}
		tail, err := sc.FinalizeBytes(ctx)
		if err != nil {
			t.Fatalf("FinalizeBytes: %v", err)
		}
		frames = append(frames, tail...)

		seenTypes := make(map[string]bool)
		var sawQuery, sawCitation, sawText bool
		for _, f := range frames {
			seenTypes[f.Event] = true
			s := string(f.Data)
			if f.Event == "response.output_item.done" && strings.Contains(s, `"web_search_call"`) && strings.Contains(s, "weather NYC today") {
				sawQuery = true
			}
			if f.Event == "response.output_text.annotation.added" && strings.Contains(s, "https://weather.example/nyc") {
				sawCitation = true
			}
			if f.Event == "response.output_text.done" && strings.Contains(s, "NYC is 18C and clear.") {
				sawText = true
			}
		}
		for _, reqEv := range []string{
			"response.created",
			"response.web_search_call.in_progress",
			"response.web_search_call.searching",
			"response.web_search_call.completed",
			"response.output_text.annotation.added",
			"response.completed",
		} {
			if !seenTypes[reqEv] {
				t.Fatalf("missing expected Responses event %q; saw=%v", reqEv, seenTypes)
			}
		}
		if !sawQuery || !sawCitation || !sawText {
			t.Fatalf("missing converted web_search data: query=%v citation=%v text=%v", sawQuery, sawCitation, sawText)
		}
		if u := sc.Usage(); u == nil || u.InputTokens != 250 || u.OutputTokens != 48 || u.WebSearchRequests != 1 {
			t.Fatalf("unexpected usage from Anthropic web_search fixture: %+v", u)
		}
	})

	// 2. OpenAI Responses real-wire web_search stream fixture -> Anthropic Messages stream
	t.Run("responses_websearch_to_anthropic", func(t *testing.T) {
		chunks := loadStreamFixture(t, "responses_websearch_stream.json")
		sc, err := relayx.NewStreamConverter(ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic, nil)
		if err != nil {
			t.Fatalf("NewStreamConverter: %v", err)
		}
		defer sc.Close()

		var frames []relayx.StreamFrame
		for _, raw := range chunks {
			fs, err := sc.PushBytes(ctx, raw)
			if err != nil {
				t.Fatalf("PushBytes: %v", err)
			}
			frames = append(frames, fs...)
		}
		tail, err := sc.FinalizeBytes(ctx)
		if err != nil {
			t.Fatalf("FinalizeBytes: %v", err)
		}
		frames = append(frames, tail...)

		var sawServerToolUse, sawActionJSON, sawCitation, sawText, sawStop bool
		for _, f := range frames {
			s := string(f.Data)
			if f.Event == "content_block_start" && strings.Contains(s, `"server_tool_use"`) && strings.Contains(s, `"ws_01"`) {
				sawServerToolUse = true
			}
			if f.Event == "content_block_delta" && strings.Contains(s, "weather NYC today") {
				sawActionJSON = true
			}
			if f.Event == "content_block_delta" && strings.Contains(s, `"citations_delta"`) && strings.Contains(s, "https://weather.example/nyc") {
				sawCitation = true
			}
			if f.Event == "content_block_delta" && strings.Contains(s, "NYC is 18C and clear.") {
				sawText = true
			}
			if f.Event == "message_stop" {
				sawStop = true
			}
		}
		if !sawServerToolUse || !sawActionJSON || !sawCitation || !sawText || !sawStop {
			t.Fatalf("responses -> anthropic web_search stream incomplete: serverTool=%v action=%v citation=%v text=%v stop=%v",
				sawServerToolUse, sawActionJSON, sawCitation, sawText, sawStop)
		}
	})

	// 3. Gemini grounding + thinking signature stream fixture -> Anthropic Messages stream
	t.Run("gemini_grounding_to_anthropic", func(t *testing.T) {
		chunks := loadStreamFixture(t, "gemini_grounding_stream.json")
		sc, err := relayx.NewStreamConverter(ir.ProtocolGemini, ir.ProtocolAnthropic, nil)
		if err != nil {
			t.Fatalf("NewStreamConverter: %v", err)
		}
		defer sc.Close()

		var frames []relayx.StreamFrame
		for _, raw := range chunks {
			fs, err := sc.PushBytes(ctx, raw)
			if err != nil {
				t.Fatalf("PushBytes: %v", err)
			}
			frames = append(frames, fs...)
		}
		tail, _ := sc.FinalizeBytes(ctx)
		frames = append(frames, tail...)

		var sawSig, sawCitation, sawText bool
		for _, f := range frames {
			s := string(f.Data)
			if strings.Contains(s, `"signature_delta"`) && strings.Contains(s, "gem_sig_01") {
				sawSig = true
			}
			if strings.Contains(s, `"citations_delta"`) && strings.Contains(s, "https://weather.example/nyc") {
				sawCitation = true
			}
			if strings.Contains(s, "NYC is 18C and clear.") {
				sawText = true
			}
		}
		if !sawSig || !sawCitation || !sawText {
			t.Fatalf("gemini grounding stream -> anthropic incomplete: sig=%v citation=%v text=%v", sawSig, sawCitation, sawText)
		}
		if u := sc.Usage(); u == nil || u.InputTokens != 250 || u.OutputTokens != 48 || u.ReasoningTokens != 12 || u.CacheReadTokens != 50 {
			t.Fatalf("unexpected usage from Gemini grounding fixture: %+v", u)
		}
	})

	// 4. Anthropic non-streaming real-wire fixture -> OpenAI Responses (with namespace restoration)
	t.Run("anthropic_response_fixture_to_responses", func(t *testing.T) {
		raw := loadFixture(t, "anthropic_response.json")
		ts := &ir.ToolSessionState{}
		ts.FlattenToolName("crm", "get_customer")

		res, err := relayx.ConvertResponseBytes(ctx, ir.ProtocolAnthropic, ir.ProtocolOpenAIResponses, raw, &relayx.Options{
			ToolState: ts,
		})
		if err != nil {
			t.Fatalf("ConvertResponseBytes: %v", err)
		}
		var out responses.Response
		if err := json.Unmarshal(res.Data, &out); err != nil {
			t.Fatalf("unmarshal responses output: %v", err)
		}
		var sawReasoning, sawCitation, sawWebSearch, sawNamespacedFunc bool
		for _, it := range out.Output {
			switch it.Type {
			case "reasoning":
				sawReasoning = true
			case "message":
				for _, c := range it.Content {
					if len(c.Annotations) > 0 && c.Annotations[0].URL == "https://go.dev/dl/" {
						sawCitation = true
					}
				}
			case "web_search_call":
				if strings.Contains(string(it.Action), "weather NYC today") {
					sawWebSearch = true
				}
			case "function_call":
				if it.Namespace == "crm" && it.Name == "get_customer" {
					sawNamespacedFunc = true
				}
			}
		}
		if !sawReasoning || !sawCitation || !sawWebSearch || !sawNamespacedFunc {
			t.Fatalf("fixture conversion incomplete: reasoning=%v citation=%v webSearch=%v namespacedFunc=%v (out=%s)",
				sawReasoning, sawCitation, sawWebSearch, sawNamespacedFunc, string(res.Data))
		}
	})
}

func TestAnthropicContentBlockDocumentAndSearchResult(t *testing.T) {
	ctx := context.Background()

	raw := []byte(`{
		"model": "claude-sonnet-4-5",
		"max_tokens": 1024,
		"messages": [{
			"role": "user",
			"content": [
				{
					"type": "document",
					"title": "Design Doc",
					"source": {
						"type": "content",
						"content": [
							{ "type": "text", "text": "RelayX uses a canonical superset IR." }
						]
					}
				},
				{
					"type": "search_result",
					"source": "https://example.com/relayx",
					"title": "RelayX Overview",
					"content": [
						{ "type": "text", "text": "Zero-dependency Go protocol converter." }
					]
				}
			]
		}]
	}`)

	res, err := relayx.ConvertRequestBytes(ctx, ir.ProtocolAnthropic, ir.ProtocolOpenAIChat, raw, nil)
	if err != nil {
		t.Fatalf("ConvertRequestBytes: %v", err)
	}
	if !strings.Contains(string(res.Data), "RelayX Overview") || !strings.Contains(string(res.Data), "Zero-dependency Go protocol converter.") {
		t.Fatalf("search_result text lost in Chat output: %s", string(res.Data))
	}
	if !strings.Contains(string(res.Data), `"Design Doc"`) {
		t.Fatalf("content document lost in Chat output: %s", string(res.Data))
	}
}
