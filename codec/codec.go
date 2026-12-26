package codec

import (
	"encoding/json"
	"sync/atomic"
)

// JSONCodec abstracts JSON serialization so host applications can swap in
// high-throughput engines (e.g. bytedance/sonic, goccy/go-json) without
// introducing third-party dependencies into relayx itself.
type JSONCodec interface {
	Marshal(v any) ([]byte, error)
	Unmarshal(data []byte, v any) error
}

type stdJSONCodec struct{}

func (stdJSONCodec) Marshal(v any) ([]byte, error)      { return json.Marshal(v) }
func (stdJSONCodec) Unmarshal(data []byte, v any) error { return json.Unmarshal(data, v) }

type codecHolder struct {
	codec JSONCodec
}

var defaultCodec atomic.Pointer[codecHolder]

func init() {
	defaultCodec.Store(&codecHolder{codec: stdJSONCodec{}})
}

// SetJSONCodec replaces the process-wide JSON codec. Passing nil resets to stdlib encoding/json.
func SetJSONCodec(c JSONCodec) {
	if c == nil {
		c = stdJSONCodec{}
	}
	defaultCodec.Store(&codecHolder{codec: c})
}

// Default returns the active JSON codec.
func Default() JSONCodec {
	return defaultCodec.Load().codec
}

// Marshal encodes v using the active JSON codec.
func Marshal(v any) ([]byte, error) {
	return defaultCodec.Load().codec.Marshal(v)
}

// Unmarshal decodes data into v using the active JSON codec.
func Unmarshal(data []byte, v any) error {
	return defaultCodec.Load().codec.Unmarshal(data, v)
}
