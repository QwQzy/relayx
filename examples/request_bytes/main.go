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

// Demonstrates gateway-style raw JSON conversion (Anthropic Messages -> Gemini generateContent)
// without manually unmarshaling/marshaling DTOs in the caller.
func main() {
	ctx := context.Background()

	rawAnthropic := []byte(`{
		"model": "claude-sonnet-4-5",
		"max_tokens": 4096,
		"system": "You are a precise math tutor.",
		"thinking": { "type": "enabled", "budget_tokens": 2048 },
		"messages": [
			{ "role": "user", "content": "Solve x^2 - 5x + 6 = 0" },
			{
				"role": "assistant",
				"content": [
					{ "type": "thinking", "thinking": "Factor into (x-2)(x-3)=0.", "signature": "sig_claude_xyz" },
					{ "type": "text", "text": "The roots are x = 2 and x = 3." }
				]
			},
			{ "role": "user", "content": "Now verify both roots." }
		],
		"tools": [
			{
				"name": "verify_equation",
				"description": "Verify candidate roots",
				"input_schema": {
					"type": "object",
					"properties": { "x": { "type": "number" } },
					"required": ["x"]
				}
			}
		]
	}`)

	res, err := relayx.ConvertRequestBytes(ctx, ir.ProtocolAnthropic, ir.ProtocolGemini, rawAnthropic, &relayx.Options{
		Model:      "gemini-2.5-pro",
		LossPolicy: ir.LossPolicySafe,
	})
	if err != nil {
		log.Fatal(err)
	}

	var pretty bytes.Buffer
	_ = json.Indent(&pretty, res.Data, "", "  ")
	fmt.Println("=== Direct Anthropic -> Gemini Request JSON (budget + signature preserved) ===")
	fmt.Println(pretty.String())
}
