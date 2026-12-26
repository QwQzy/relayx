package relayx

import (
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/gemini"
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

func init() {
	Register(chat.New())
	Register(responses.New())
	Register(anthropic.New())
	Register(gemini.New())
}
