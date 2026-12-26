package relayx

import (
	"context"
	"sync"

	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

// Options is an alias for protocol.Options exposed at the top-level package for caller ergonomics.
type Options = protocol.Options

// StreamFrame is an alias for protocol.StreamFrame.
type StreamFrame = protocol.StreamFrame

// RequestResult holds the output of a request conversion along with canonical metadata and diagnostics.
type RequestResult struct {
	From        ir.Protocol
	To          ir.Protocol
	Value       any
	Data        []byte
	IR          *ir.Request
	ToolState   *ir.ToolSessionState
	Diagnostics []ir.Diagnostic
}

// ResponseResult holds the output of a non-streaming response conversion.
type ResponseResult struct {
	From        ir.Protocol
	To          ir.Protocol
	Value       any
	Data        []byte
	IR          *ir.Response
	Usage       *ir.Usage
	Diagnostics []ir.Diagnostic
}

type convertEnv struct {
	cc    protocol.ConvertContext
	opts  Options
	diags ir.DiagnosticCollector
}

var convertEnvPool = sync.Pool{
	New: func() any {
		e := &convertEnv{}
		e.cc.Options = &e.opts
		e.cc.Diagnostics = &e.diags
		return e
	},
}

func acquireConvertEnv(ctx context.Context, opts *Options, initToolState bool) *convertEnv {
	e := convertEnvPool.Get().(*convertEnv)
	if ctx == nil {
		ctx = context.Background()
	}
	if opts != nil {
		e.opts = *opts
	} else {
		e.opts = Options{}
	}
	if initToolState && e.opts.ToolState == nil {
		e.opts.ToolState = &ir.ToolSessionState{}
	}
	e.diags.Reset()
	e.cc.Ctx = ctx
	e.cc.Options = &e.opts
	e.cc.Diagnostics = &e.diags
	return e
}

func releaseConvertEnv(e *convertEnv) {
	e.cc.Ctx = nil
	e.opts = Options{}
	e.diags.Reset()
	convertEnvPool.Put(e)
}

// ConvertRequest converts a typed protocol DTO from `from` to `to`.
func ConvertRequest(ctx context.Context, from, to ir.Protocol, req any, opts *Options) (*RequestResult, error) {
	src, err := resolveAdapter(from)
	if err != nil {
		return nil, err
	}
	dst, err := resolveAdapter(to)
	if err != nil {
		return nil, err
	}

	env := acquireConvertEnv(ctx, opts, true)
	defer releaseConvertEnv(env)

	canonical, err := src.DecodeRequest(&env.cc, req)
	if err != nil {
		return nil, err
	}
	canonical.SourceProtocol = from
	if env.opts.Model != "" {
		canonical.Model = env.opts.Model
	}

	out, err := dst.EncodeRequest(&env.cc, canonical)
	if err != nil {
		return nil, err
	}

	diags := env.diags.Stamp(from, to)
	res := &RequestResult{
		From:        from,
		To:          to,
		Value:       out,
		IR:          canonical,
		ToolState:   env.opts.ToolState,
		Diagnostics: diags,
	}
	if err := ir.CheckLossPolicy(env.opts.LossPolicy, diags); err != nil {
		return res, err
	}
	return res, nil
}

// ConvertRequestBytes converts raw JSON bytes from `from` directly to `to` JSON bytes.
func ConvertRequestBytes(ctx context.Context, from, to ir.Protocol, data []byte, opts *Options) (*RequestResult, error) {
	src, err := resolveAdapter(from)
	if err != nil {
		return nil, err
	}
	dst, err := resolveAdapter(to)
	if err != nil {
		return nil, err
	}

	env := acquireConvertEnv(ctx, opts, true)
	defer releaseConvertEnv(env)

	canonical, err := src.DecodeRequestBytes(&env.cc, data)
	if err != nil {
		return nil, err
	}
	canonical.SourceProtocol = from
	if env.opts.Model != "" {
		canonical.Model = env.opts.Model
	}

	outBytes, err := dst.EncodeRequestBytes(&env.cc, canonical)
	if err != nil {
		return nil, err
	}

	diags := env.diags.Stamp(from, to)
	res := &RequestResult{
		From:        from,
		To:          to,
		Data:        outBytes,
		IR:          canonical,
		ToolState:   env.opts.ToolState,
		Diagnostics: diags,
	}
	if err := ir.CheckLossPolicy(env.opts.LossPolicy, diags); err != nil {
		return res, err
	}
	return res, nil
}

// ConvertResponse converts a non-streaming typed response DTO from `from` to `to`.
func ConvertResponse(ctx context.Context, from, to ir.Protocol, resp any, opts *Options) (*ResponseResult, error) {
	src, err := resolveAdapter(from)
	if err != nil {
		return nil, err
	}
	dst, err := resolveAdapter(to)
	if err != nil {
		return nil, err
	}

	env := acquireConvertEnv(ctx, opts, false)
	defer releaseConvertEnv(env)

	canonical, err := src.DecodeResponse(&env.cc, resp)
	if err != nil {
		return nil, err
	}
	canonical.SourceProtocol = from
	if env.opts.Model != "" {
		canonical.Model = env.opts.Model
	}

	out, err := dst.EncodeResponse(&env.cc, canonical)
	if err != nil {
		return nil, err
	}

	return &ResponseResult{
		From:        from,
		To:          to,
		Value:       out,
		IR:          canonical,
		Usage:       canonical.Usage,
		Diagnostics: env.diags.Stamp(from, to),
	}, nil
}

// ConvertResponseBytes converts a non-streaming raw JSON response from `from` to `to` JSON bytes.
func ConvertResponseBytes(ctx context.Context, from, to ir.Protocol, data []byte, opts *Options) (*ResponseResult, error) {
	src, err := resolveAdapter(from)
	if err != nil {
		return nil, err
	}
	dst, err := resolveAdapter(to)
	if err != nil {
		return nil, err
	}

	env := acquireConvertEnv(ctx, opts, false)
	defer releaseConvertEnv(env)

	canonical, err := src.DecodeResponseBytes(&env.cc, data)
	if err != nil {
		return nil, err
	}
	canonical.SourceProtocol = from
	if env.opts.Model != "" {
		canonical.Model = env.opts.Model
	}

	outBytes, err := dst.EncodeResponseBytes(&env.cc, canonical)
	if err != nil {
		return nil, err
	}

	return &ResponseResult{
		From:        from,
		To:          to,
		Data:        outBytes,
		IR:          canonical,
		Usage:       canonical.Usage,
		Diagnostics: env.diags.Stamp(from, to),
	}, nil
}
