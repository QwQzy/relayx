package ir

import (
	"context"
	"encoding/base64"
	"strings"
)

// MediaSourceType identifies how a multimodal payload is referenced.
type MediaSourceType string

const (
	MediaSourceURL       MediaSourceType = "url"
	MediaSourceBase64    MediaSourceType = "base64"
	MediaSourceFileID    MediaSourceType = "file_id"
	MediaSourceFileURI   MediaSourceType = "file_uri"
	MediaSourcePlainText MediaSourceType = "text" // Anthropic plain-text document source
)

// MediaSource represents an image, audio, video, or document payload in a protocol-neutral way.
type MediaSource struct {
	Type       MediaSourceType `json:"type"`
	URL        string          `json:"url,omitempty"`
	MediaType  string          `json:"media_type,omitempty"` // MIME type, e.g. image/png, application/pdf, audio/wav, video/mp4
	Data       string          `json:"data,omitempty"`       // Raw base64 (without data: prefix) or UTF-8 text when Type == MediaSourcePlainText
	FileID     string          `json:"file_id,omitempty"`    // OpenAI / Anthropic file_id
	FileURI    string          `json:"file_uri,omitempty"`   // Gemini fileData.fileUri
	Filename   string          `json:"filename,omitempty"`
	Detail     string          `json:"detail,omitempty"`     // OpenAI image detail: auto/low/high
	Format     string          `json:"format,omitempty"`     // Audio format: wav/mp3/pcm/etc.
	SampleRate *int            `json:"sample_rate,omitempty"`

	// Audio output metadata (OpenAI Chat Completions audio response)
	AudioID         string `json:"audio_id,omitempty"`
	AudioTranscript string `json:"audio_transcript,omitempty"`
	AudioExpiresAt  int64  `json:"audio_expires_at,omitempty"`

	// Video preprocessing metadata (Gemini videoMetadata)
	VideoStartOffset string   `json:"video_start_offset,omitempty"`
	VideoEndOffset   string   `json:"video_end_offset,omitempty"`
	VideoFPS         *float64 `json:"video_fps,omitempty"`

	// Document metadata (Anthropic context / Gemini documentMetadata)
	DocumentContext string `json:"document_context,omitempty"`
	StartPage       *int   `json:"start_page,omitempty"`
	EndPage         *int   `json:"end_page,omitempty"`
}

// ResolvedMedia is returned by a host MediaResolver when fetching remote URLs.
type ResolvedMedia struct {
	MediaType string
	Data      string // Raw base64 without data: prefix
}

// MediaResolver is an optional host hook used when a target protocol requires
// inline base64 data (e.g., Gemini inlineData or OpenAI input_audio)
// but the source request only supplied a remote HTTP(S) URL.
type MediaResolver interface {
	ResolveURL(ctx context.Context, url string) (*ResolvedMedia, error)
}

// MediaResolverFunc adapts a plain function to MediaResolver.
type MediaResolverFunc func(ctx context.Context, url string) (*ResolvedMedia, error)

func (f MediaResolverFunc) ResolveURL(ctx context.Context, url string) (*ResolvedMedia, error) {
	return f(ctx, url)
}

// ParseDataURI splits a data:[<mediatype>][;base64],<data> URI into MIME type and payload.
func ParseDataURI(uri string) (mediaType, payload string, isBase64, ok bool) {
	rest, found := strings.CutPrefix(uri, "data:")
	if !found {
		return "", "", false, false
	}
	meta, data, found := strings.Cut(rest, ",")
	if !found {
		return "", "", false, false
	}
	mt, params, hasParams := strings.Cut(meta, ";")
	if mt == "" {
		mt = "application/octet-stream"
	}
	if hasParams && strings.Contains(strings.ToLower(params), "base64") {
		isBase64 = true
	}
	return strings.TrimSpace(mt), data, isBase64, true
}

// FormatDataURI builds a base64 data URI from a MIME type and raw base64 data.
func FormatDataURI(mediaType, b64 string) string {
	if strings.HasPrefix(b64, "data:") {
		return b64
	}
	if mediaType == "" {
		mediaType = "application/octet-stream"
	}
	return "data:" + mediaType + ";base64," + b64
}

// PlainTextToBase64 encodes UTF-8 text into standard base64 for protocols that require inline bytes.
func PlainTextToBase64(s string) string {
	return base64.StdEncoding.EncodeToString([]byte(s))
}

// Base64ToPlainText decodes base64 text bytes back to UTF-8 string.
func Base64ToPlainText(b64 string) (string, bool) {
	b, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return "", false
	}
	return string(b), true
}

// InferMIMEType infers a sensible MIME type from filename/URL extension or explicit fallback.
func InferMIMEType(nameOrURL, fallback string) string {
	lower := strings.ToLower(nameOrURL)
	if i := strings.IndexByte(lower, '?'); i >= 0 {
		lower = lower[:i]
	}
	switch {
	case strings.HasSuffix(lower, ".png"):
		return "image/png"
	case strings.HasSuffix(lower, ".jpg"), strings.HasSuffix(lower, ".jpeg"):
		return "image/jpeg"
	case strings.HasSuffix(lower, ".webp"):
		return "image/webp"
	case strings.HasSuffix(lower, ".gif"):
		return "image/gif"
	case strings.HasSuffix(lower, ".pdf"):
		return "application/pdf"
	case strings.HasSuffix(lower, ".txt"):
		return "text/plain"
	case strings.HasSuffix(lower, ".md"):
		return "text/markdown"
	case strings.HasSuffix(lower, ".csv"):
		return "text/csv"
	case strings.HasSuffix(lower, ".html"), strings.HasSuffix(lower, ".htm"):
		return "text/html"
	case strings.HasSuffix(lower, ".json"):
		return "application/json"
	case strings.HasSuffix(lower, ".wav"):
		return "audio/wav"
	case strings.HasSuffix(lower, ".mp3"):
		return "audio/mpeg"
	case strings.HasSuffix(lower, ".ogg"):
		return "audio/ogg"
	case strings.HasSuffix(lower, ".flac"):
		return "audio/flac"
	case strings.HasSuffix(lower, ".m4a"), strings.HasSuffix(lower, ".aac"):
		return "audio/aac"
	case strings.HasSuffix(lower, ".mp4"):
		return "video/mp4"
	case strings.HasSuffix(lower, ".webm"):
		return "video/webm"
	case strings.HasSuffix(lower, ".mov"):
		return "video/quicktime"
	default:
		return fallback
	}
}

// AudioFormatToMIME converts OpenAI short audio format names (wav/mp3/...) to standard MIME types.
func AudioFormatToMIME(format string) string {
	f := strings.ToLower(strings.TrimSpace(format))
	if strings.HasPrefix(f, "audio/") {
		return f
	}
	switch f {
	case "wav":
		return "audio/wav"
	case "mp3":
		return "audio/mpeg"
	case "ogg":
		return "audio/ogg"
	case "flac":
		return "audio/flac"
	case "pcm", "pcm16":
		return "audio/pcm"
	case "aac", "m4a":
		return "audio/aac"
	default:
		if f == "" {
			return "audio/wav"
		}
		return "audio/" + f
	}
}

// MIMEToAudioFormat converts standard audio MIME types to OpenAI short audio format names.
func MIMEToAudioFormat(mime string) string {
	switch strings.ToLower(strings.TrimSpace(mime)) {
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/wav", "audio/x-wav":
		return "wav"
	case "audio/ogg":
		return "ogg"
	case "audio/flac":
		return "flac"
	case "audio/pcm":
		return "pcm"
	case "audio/aac", "audio/mp4":
		return "aac"
	default:
		if rest, ok := strings.CutPrefix(strings.ToLower(mime), "audio/"); ok && rest != "" {
			return rest
		}
		return "wav"
	}
}
