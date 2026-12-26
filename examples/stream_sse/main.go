package main

import (
	"context"
	"fmt"
	"log"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
)

// Demonstrates stateful streaming conversion from OpenAI Chat Completions SSE chunks
// into Anthropic Messages SSE frames, with sync.Pool recycling via defer conv.Close().
func main() {
	ctx := context.Background()

	conv, err := relayx.NewStreamConverter(ir.ProtocolOpenAIChat, ir.ProtocolAnthropic, &relayx.Options{
		StreamID:           "msg_demo_01",
		StreamModel:        "claude-sonnet-4-5",
		StreamIncludeUsage: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer conv.Close()

	upstreamChunks := [][]byte{
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Thinking through the answer... "}}]}`),
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[{"index":0,"delta":{"content":"Hello, "}}]}`),
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[{"index":0,"delta":{"content":"RelayX!"}}]}`),
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_time","arguments":"{\"tz\":"}}]}}]}`),
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"UTC\"}"}}]},"finish_reason":"tool_calls"}]}`),
		[]byte(`{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1735000000,"model":"gpt-5","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":18,"total_tokens":60}}`),
	}

	emit := func(frames []relayx.StreamFrame) {
		for _, f := range frames {
			if f.Event != "" {
				fmt.Printf("event: %s\n", f.Event)
			}
			fmt.Printf("data: %s\n\n", string(f.Data))
		}
	}

	for _, raw := range upstreamChunks {
		frames, err := conv.PushBytes(ctx, raw)
		if err != nil {
			log.Fatal(err)
		}
		emit(frames)
	}

	tail, err := conv.FinalizeBytes(ctx)
	if err != nil {
		log.Fatal(err)
	}
	emit(tail)

	if u := conv.Usage(); u != nil {
		fmt.Printf("=== Accumulated Usage: input=%d output=%d total=%d ===\n", u.InputTokens, u.OutputTokens, u.TotalTokens)
	}
}
