package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/openai/chat"
)

func main() {
	ctx := context.Background()

	maxTokens := 2048
	temp := 0.3
	req := &chat.Request{
		Model:               "claude-sonnet-4-5",
		MaxCompletionTokens: &maxTokens,
		Temperature:         &temp,
		ReasoningEffort:     "medium",
		Messages: []chat.Message{
			{Role: "system", Content: chat.StringContent("You are a concise Go systems engineer.")},
			{Role: "user", Content: chat.StringContent("Explain sync.Pool in one paragraph.")},
		},
		Tools: []chat.Tool{{
			Type: "function",
			Function: &chat.FunctionDef{
				Name:        "search_docs",
				Description: "Search internal Go documentation",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}`),
			},
		}},
		ToolChoice: json.RawMessage(`"auto"`),
	}

	res, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIChat, ir.ProtocolAnthropic, req, nil)
	if err != nil {
		log.Fatal(err)
	}

	claudeReq := res.Value.(*anthropic.Request)
	out, _ := json.MarshalIndent(claudeReq, "", "  ")
	fmt.Println("=== Converted Anthropic Messages Request ===")
	fmt.Println(string(out))

	if len(res.Diagnostics) > 0 {
		fmt.Println("\n=== Diagnostics ===")
		for _, d := range res.Diagnostics {
			fmt.Printf("[%s] %s (%s): %s\n", d.Severity, d.Code, d.Path, d.Message)
		}
	}
}
