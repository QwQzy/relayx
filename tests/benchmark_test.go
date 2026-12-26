package tests

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
)

func BenchmarkRequestConvert(b *testing.B) {
	ctx := context.Background()
	samples := sampleRequests()
	rawByProto := make(map[ir.Protocol][]byte, len(samples))
	for p, req := range samples {
		data, err := json.Marshal(req)
		if err != nil {
			b.Fatal(err)
		}
		rawByProto[p] = data
	}

	pairs := [][2]ir.Protocol{
		{ir.ProtocolOpenAIChat, ir.ProtocolAnthropic},
		{ir.ProtocolOpenAIResponses, ir.ProtocolAnthropic},
		{ir.ProtocolAnthropic, ir.ProtocolGemini},
		{ir.ProtocolGemini, ir.ProtocolOpenAIResponses},
	}

	for _, pair := range pairs {
		from, to := pair[0], pair[1]
		b.Run("Typed/"+string(from)+"_to_"+string(to), func(b *testing.B) {
			req := samples[from]
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := relayx.ConvertRequest(ctx, from, to, req, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run("Bytes/"+string(from)+"_to_"+string(to), func(b *testing.B) {
			raw := rawByProto[from]
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := relayx.ConvertRequestBytes(ctx, from, to, raw, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkStreamConvert(b *testing.B) {
	ctx := context.Background()
	streams := sampleStreamChunks()
	rawStreams := make(map[ir.Protocol][][]byte, len(streams))
	for p, chunks := range streams {
		list := make([][]byte, len(chunks))
		for i, ch := range chunks {
			raw, err := json.Marshal(ch)
			if err != nil {
				b.Fatal(err)
			}
			list[i] = raw
		}
		rawStreams[p] = list
	}

	pairs := [][2]ir.Protocol{
		{ir.ProtocolOpenAIChat, ir.ProtocolOpenAIResponses},
		{ir.ProtocolAnthropic, ir.ProtocolOpenAIChat},
		{ir.ProtocolAnthropic, ir.ProtocolGemini},
		{ir.ProtocolGemini, ir.ProtocolAnthropic},
	}

	for _, pair := range pairs {
		from, to := pair[0], pair[1]
		b.Run(string(from)+"_to_"+string(to), func(b *testing.B) {
			input := rawStreams[from]
			opts := &relayx.Options{StreamIncludeUsage: true, EmitSequenceNumber: true}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				conv, err := relayx.NewStreamConverter(from, to, opts)
				if err != nil {
					b.Fatal(err)
				}
				for _, chunk := range input {
					if _, err := conv.PushBytes(ctx, chunk); err != nil {
						b.Fatal(err)
					}
				}
				if _, err := conv.FinalizeBytes(ctx); err != nil {
					b.Fatal(err)
				}
				conv.Close()
			}
		})
	}
}
