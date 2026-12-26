package gemini

// StreamChunk represents a single Gemini streamGenerateContent SSE chunk.
// Wire-wise Gemini streams partial GenerateContentResponse frames with the exact same schema.
type StreamChunk = Response
