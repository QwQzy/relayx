package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/openai/chat"
)

// Demonstrates multimodal request conversion (Text + Image URL + Base64 PDF + Audio)
// from OpenAI Chat Completions to Gemini generateContent using a host MediaResolver.
func main() {
	ctx := context.Background()

	const tinyPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
	const tinyPDF = "JVBERi0xLjQKMSAwIG9iago8PD4+CmVuZG9iag=="
	const tinyWAV = "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="

	req := &chat.Request{
		Model: "gemini-2.5-pro",
		Messages: []chat.Message{{
			Role: "user",
			Content: chat.PartsContent([]chat.ContentPart{
				{Type: "text", Text: "Compare the image, PDF, and audio clip."},
				{Type: "image_url", ImageURL: &chat.ImageURL{URL: "https://example.com/diagram.png", Detail: "high"}},
				{Type: "file", File: &chat.FilePart{FileData: "data:application/pdf;base64," + tinyPDF, Filename: "spec.pdf"}},
				{Type: "input_audio", InputAudio: &chat.InputAudio{Data: tinyWAV, Format: "wav"}},
			}),
		}},
	}

	// Host resolver downloads remote URLs into base64 when target prefers inline bytes.
	resolver := ir.MediaResolverFunc(func(_ context.Context, url string) (*ir.ResolvedMedia, error) {
		fmt.Printf("[MediaResolver] fetched %s\n", url)
		return &ir.ResolvedMedia{MediaType: "image/png", Data: tinyPNG}, nil
	})

	res, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIChat, ir.ProtocolGemini, req, &relayx.Options{
		MediaResolver: resolver,
	})
	if err != nil {
		log.Fatal(err)
	}

	raw, _ := json.Marshal(res.Value)
	var pretty bytes.Buffer
	_ = json.Indent(&pretty, raw, "", "  ")
	fmt.Println("=== Converted Gemini Multimodal Request ===")
	fmt.Println(pretty.String())
}
