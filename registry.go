package relayx

import (
	"fmt"
	"sync"

	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

var (
	registryMu sync.RWMutex
	adapters   = make(map[ir.Protocol]protocol.Adapter, 4)
)

// Register registers a protocol adapter. Built-in protocols register themselves in init
// or via DefaultRegistry, and callers may also register custom protocols.
func Register(adapter protocol.Adapter) {
	if adapter == nil {
		panic("relayx: nil protocol adapter")
	}
	p := adapter.Protocol()
	if p == "" {
		panic("relayx: protocol adapter returned empty protocol id")
	}
	registryMu.Lock()
	defer registryMu.Unlock()
	adapters[p] = adapter
}

// Lookup returns the registered adapter for p.
func Lookup(p ir.Protocol) (protocol.Adapter, bool) {
	registryMu.RLock()
	defer registryMu.RUnlock()
	a, ok := adapters[p]
	return a, ok
}

// RegisteredProtocols lists all currently registered protocol identifiers.
func RegisteredProtocols() []ir.Protocol {
	registryMu.RLock()
	defer registryMu.RUnlock()
	out := make([]ir.Protocol, 0, len(adapters))
	for p := range adapters {
		out = append(out, p)
	}
	return out
}

func resolveAdapter(p ir.Protocol) (protocol.Adapter, error) {
	if p == "" {
		return nil, fmt.Errorf("relayx: protocol is required")
	}
	a, ok := Lookup(p)
	if !ok {
		return nil, ir.ErrUnsupportedProtocol(p)
	}
	return a, nil
}
