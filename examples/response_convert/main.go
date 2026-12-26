package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
)

// Demonstrates non-streaming response conversion (Anthropic Messages -> OpenAI Responses)
// and inspecting unified token usage (including cache read/write breakdown).
func main() {
	ctx := context.Background()

	rawAnthropicResp := []byte(`{
		"id": "msg_01XYZ",
		"type": "message",
		"role": "assistant",
		"model": "claude-sonnet-4-5",
		"content": [
			{ "type": "thinking", "thinking": "Need to call get_weather for Tokyo.", "signature": "sig_01" },
			{ "type": "text", "text": "Let me check the weather in Tokyo." },
			{ "type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": { "city": "Tokyo" } }
		],
		"stop_reason": "tool_use",
		"usage": {
			"input_tokens": 120,
			"cache_read_input_tokens": 80,
			"cache_creation_input_tokens": 40,
			"output_tokens": 55,
			"cache_creation": {
				"ephemeral_5m_input_tokens": 30,
				"ephemeral_1h_input_tokens": 10
			}
		}
	}`)

	res, err := relayx.ConvertResponseBytes(ctx, ir.ProtocolAnthropic, ir.ProtocolOpenAIResponses, rawAnthropicResp, nil)
	if err != nil {
		log.Fatal(err)
	}

	var pretty bytes.Buffer
	_ = json.Indent(&pretty, res.Data, "", "  ")
	fmt.Println("=== Converted OpenAI Responses JSON ===")
	fmt.Println(pretty.String())

	fmt.Printf("\n=== Canonical Usage ===\n")
	fmt.Printf("Input=%d Output=%d Total=%d CacheRead=%d CacheWrite=%d (5m=%d, 1h=%d)\n",
		res.Usage.InputTokens,
		res.Usage.OutputTokens,
		res.Usage.TotalTokens,
		res.Usage.CacheReadTokens,
		res.Usage.CacheWriteTokens,
		res.Usage.CacheWrite5mTokens,
		res.Usage.CacheWrite1hTokens,
	)
}
