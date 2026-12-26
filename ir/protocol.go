package ir

import "fmt"

// Protocol identifies one of the wire protocols supported by RelayX.
type Protocol string

const (
	ProtocolOpenAIChat      Protocol = "openai_chat"
	ProtocolOpenAIResponses Protocol = "openai_responses"
	ProtocolAnthropic       Protocol = "anthropic"
	ProtocolGemini          Protocol = "gemini"
)

// Valid reports whether p is a known built-in protocol.
func (p Protocol) Valid() bool {
	switch p {
	case ProtocolOpenAIChat, ProtocolOpenAIResponses, ProtocolAnthropic, ProtocolGemini:
		return true
	default:
		return false
	}
}

func (p Protocol) String() string {
	return string(p)
}

// ErrUnsupportedProtocol returns a descriptive error for an unknown protocol identifier.
func ErrUnsupportedProtocol(p Protocol) error {
	return fmt.Errorf("relayx: unsupported protocol %q", p)
}
