package ir

import (
	"fmt"
	"strings"
)

// Severity classifies the impact of a cross-protocol conversion diagnostic.
type Severity string

const (
	// SeverityInfo notes a lossless normalization or automatic adjustment
	// (e.g., default max_tokens filled, field renamed/restructured with equivalent semantics).
	SeverityInfo Severity = "info"
	// SeverityWarning notes a presentation-level or non-critical field difference
	// where core prompt/tool semantics remain intact.
	SeverityWarning Severity = "warning"
	// SeverityError notes a semantic change or dropped capability that cannot be
	// faithfully represented by the target protocol (e.g., unsupported media or hosted tool).
	SeverityError Severity = "error"
)

// LossPolicy controls how request conversions react to diagnostics.
type LossPolicy string

const (
	// LossPolicyAllow completes conversion and returns all diagnostics.
	LossPolicyAllow LossPolicy = "allow"
	// LossPolicySafe fails request conversion when any SeverityError diagnostic is emitted.
	LossPolicySafe LossPolicy = "safe"
	// LossPolicyStrict fails request conversion when any SeverityWarning or SeverityError diagnostic is emitted.
	LossPolicyStrict LossPolicy = "strict"
)

// Diagnostic records a single adjustment, fallback, or protocol-level loss during conversion.
type Diagnostic struct {
	Code     string   `json:"code"`
	Path     string   `json:"path,omitempty"`
	Message  string   `json:"message"`
	Severity Severity `json:"severity"`
	From     Protocol `json:"from,omitempty"`
	To       Protocol `json:"to,omitempty"`
}

// ConversionLossError is returned when diagnostics violate the active LossPolicy.
type ConversionLossError struct {
	Policy      LossPolicy
	Diagnostics []Diagnostic
}

func (e *ConversionLossError) Error() string {
	if e == nil || len(e.Diagnostics) == 0 {
		return fmt.Sprintf("relayx: conversion blocked by loss policy %q", e.Policy)
	}
	parts := make([]string, 0, len(e.Diagnostics))
	for _, d := range e.Diagnostics {
		if d.Path != "" {
			parts = append(parts, fmt.Sprintf("[%s] %s (%s): %s", d.Severity, d.Code, d.Path, d.Message))
		} else {
			parts = append(parts, fmt.Sprintf("[%s] %s: %s", d.Severity, d.Code, d.Message))
		}
	}
	return fmt.Sprintf("relayx: conversion blocked by loss policy %q: %s", e.Policy, strings.Join(parts, "; "))
}

// CheckLossPolicy evaluates diagnostics against policy and returns a *ConversionLossError if violated.
func CheckLossPolicy(policy LossPolicy, diagnostics []Diagnostic) error {
	if policy == "" || policy == LossPolicyAllow || len(diagnostics) == 0 {
		return nil
	}
	var blocking []Diagnostic
	for _, d := range diagnostics {
		switch policy {
		case LossPolicySafe:
			if d.Severity == SeverityError {
				blocking = append(blocking, d)
			}
		case LossPolicyStrict:
			if d.Severity == SeverityWarning || d.Severity == SeverityError {
				blocking = append(blocking, d)
			}
		}
	}
	if len(blocking) == 0 {
		return nil
	}
	return &ConversionLossError{
		Policy:      policy,
		Diagnostics: blocking,
	}
}

// DiagnosticCollector collects deduplicated diagnostics across decode/encode stages.
type DiagnosticCollector struct {
	items []Diagnostic
	seen  map[diagKey]struct{}
}

type diagKey struct {
	code     string
	path     string
	severity Severity
	from     Protocol
	to       Protocol
}

// Add appends a diagnostic if an identical (code, path, severity, from, to) has not been recorded.
func (c *DiagnosticCollector) Add(d Diagnostic) {
	if c == nil {
		return
	}
	if d.Severity == "" {
		d.Severity = SeverityWarning
	}
	if c.seen == nil {
		c.seen = make(map[diagKey]struct{}, 4)
	}
	k := diagKey{
		code:     d.Code,
		path:     d.Path,
		severity: d.Severity,
		from:     d.From,
		to:       d.To,
	}
	if _, exists := c.seen[k]; exists {
		return
	}
	c.seen[k] = struct{}{}
	c.items = append(c.items, d)
}

// Addf is a convenience helper to record a diagnostic.
func (c *DiagnosticCollector) Addf(severity Severity, code, path, format string, args ...any) {
	if c == nil {
		return
	}
	c.Add(Diagnostic{
		Code:     code,
		Path:     path,
		Severity: severity,
		Message:  fmt.Sprintf(format, args...),
	})
}

// Stamp fills empty From/To fields on all collected diagnostics and returns a copy.
func (c *DiagnosticCollector) Stamp(from, to Protocol) []Diagnostic {
	if c == nil || len(c.items) == 0 {
		return nil
	}
	out := make([]Diagnostic, len(c.items))
	for i, d := range c.items {
		if d.From == "" {
			d.From = from
		}
		if d.To == "" {
			d.To = to
		}
		out[i] = d
	}
	return out
}

// Items returns the currently recorded diagnostics.
func (c *DiagnosticCollector) Items() []Diagnostic {
	if c == nil || len(c.items) == 0 {
		return nil
	}
	out := make([]Diagnostic, len(c.items))
	copy(out, c.items)
	return out
}

// Reset clears collected diagnostics while retaining underlying slice and map capacity for reuse.
func (c *DiagnosticCollector) Reset() {
	if c == nil {
		return
	}
	clear(c.items)
	c.items = c.items[:0]
	if c.seen != nil {
		clear(c.seen)
	}
}
