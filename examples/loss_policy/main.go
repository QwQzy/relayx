package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

// Demonstrates LossPolicy (allow / safe / strict) so callers can decide whether
// protocol-incompatible fields should be reported as diagnostics or rejected up front.
func main() {
	ctx := context.Background()
	text := "Search our knowledge base for Q4 revenue."
	req := &responses.Request{
		Model: "gpt-5",
		Input: responses.Input{Text: &text},
		Tools: []responses.Tool{{
			Type: "file_search",
			Raw:  json.RawMessage(`{"type":"file_search","vector_store_ids":["vs_q4_2026"]}`),
		}},
	}

	// 1. LossPolicyAllow (default): completes conversion and surfaces diagnostics.
	res, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic, req, &relayx.Options{
		LossPolicy: ir.LossPolicyAllow,
	})
	fmt.Printf("[allow] err=%v, diagnostics=%d\n", err, len(res.Diagnostics))
	for _, d := range res.Diagnostics {
		fmt.Printf("  - [%s] %s (%s): %s\n", d.Severity, d.Code, d.Path, d.Message)
	}

	// 2. LossPolicySafe: blocks conversion when any SeverityError diagnostic occurs.
	_, err = relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic, req, &relayx.Options{
		LossPolicy: ir.LossPolicySafe,
	})
	var lossErr *ir.ConversionLossError
	if errors.As(err, &lossErr) {
		fmt.Printf("[safe] blocked as expected: %v\n", lossErr)
	}
}
