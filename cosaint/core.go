// Package main provides the foundational CPN primitives.
package main

// core.go — The Universal Plumbing of the Cosaint AI Engine
//
// This file defines the strict, generic boundaries of the Colored Petri Net (CPN).
// It knows NOTHING about solar data, splines, or any domain-specific math.
// Its only job is to move tokens of type T safely between goroutines.
//
// BEGINNER GO NOTE: The [T any] syntax is called a "type parameter" (generics).
// When you write NewPlace[SolarBatch](...), the Go compiler generates a concrete
// version of this code that uses SolarBatch everywhere T appears. This process
// is called "monomorphization" — the compiler writes the typed code FOR you.
// This means zero interface overhead at runtime: no boxing, no heap allocations
// for the type dispatch itself.

import "fmt"

// ─────────────────────────────────────────────────────────────────────────────
// 1. THE UNIVERSAL ENVELOPE (The "Color" of the Token)
//
// In CPN theory, every token has a "color" — a type that describes its data.
// Here, the Envelope is the carrier struct. It wraps ANY payload T with the
// metadata the network needs for routing and priority decisions.
//
// CPN Analogy: This is equivalent to a colored token on a Petri Net arc.
// ─────────────────────────────────────────────────────────────────────────────

// Envelope wraps ANY payload T with the metadata the network needs for routing and priority decisions.
type Envelope[T any] struct {
	// ID is a unique string identifier for this token, used for tracing and
	// debugging. In production it would be a UUID or a structured trace key.
	ID string

	// Priority determines processing urgency.
	//   0 = Standard flow (normal feed-forward or backprop token)
	//   1 = Reptilian Override (immediate hardware reflex, bypasses queue backpressure)
	Priority int

	// Payload is the strongly-typed data this token carries.
	// The compiler generates a dedicated field for whatever T is — no interface{}.
	Payload T
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. THE PLACE (The Decoupled Buffer / State Manager)
//
// In CPN theory, a Place is a node that HOLDS tokens. In this Go implementation,
// a Place wraps a Go channel (chan). The channel IS the place's buffer.
//
// BEGINNER GO NOTE: A channel (chan) is a typed pipe between goroutines.
// It is the core of Go's concurrency model. Writing to a buffered channel
// does not block the sender unless the buffer is full. This gives us natural
// backpressure: if a downstream Place fills up, upstream work automatically
// slows down — no locks, no mutexes, no shared memory required.
//
// CPN Analogy: The Place's Queue is its "marking" — the set of tokens it holds.
// ─────────────────────────────────────────────────────────────────────────────

// Place is a decoupled buffer and state manager that holds tokens in a channel.
type Place[T any] struct {
	// Name is a human-readable label used in logging and diagnostics.
	Name string

	// Queue is the underlying buffered channel. All tokens flow through here.
	// Making this exported allows external goroutines (e.g., main.go) to
	// inject or drain tokens directly when wiring the network.
	Queue chan Envelope[T]

	// Capacity records the channel buffer size for observability/metrics.
	Capacity int
}

// NewPlace constructs and initializes a Place with a named, buffered channel.
//
// BEGINNER GO NOTE: make(chan Envelope[T], capacity) creates a channel that can
// hold up to `capacity` tokens without blocking the sender. This is a buffered
// channel. An unbuffered channel (capacity 0) would block the sender until a
// receiver is ready — useful for strict synchronization but risky for throughput.
//
// We use a pointer receiver (*Place[T]) so the caller shares the same Place
// instance, not a copy. A copy would have a separate, empty channel.
func NewPlace[T any](name string, capacity int) *Place[T] {
	return &Place[T]{
		Name:     name,
		Queue:    make(chan Envelope[T], capacity),
		Capacity: capacity,
	}
}

// Put deposits a token into the Place's buffer.
// If the buffer is full, this call blocks the calling goroutine until
// a consumer removes a token — this is the backpressure mechanism at work.
func (p *Place[T]) Put(env Envelope[T]) {
	p.Queue <- env
}

// Take removes and returns the next token from the Place's buffer.
// If the buffer is empty, this call blocks until a producer adds a token.
// This is the "firing" precondition in CPN theory: a transition can only
// fire when its input place has a token available.
func (p *Place[T]) Take() Envelope[T] {
	return <-p.Queue
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. THE TRANSITION (The Stateless, Agnostic Actor)
//
// In CPN theory, a Transition fires by consuming tokens from input Places
// and producing tokens into output Places. In this implementation, the
// Transition is a long-lived goroutine that loops forever, consuming one
// token at a time from its input Place, running its injected Logic function,
// and depositing the result into its output Place.
//
// CRITICAL DESIGN RULE: The Transition is STATELESS. It owns no internal
// storage. All state lives in Places (channels). This matches the Actor Model
// and prevents any race conditions: there is nothing to race over.
//
// The `Logic func(T) T` field is a "first-class function" in Go — a function
// stored as a value. This is how we inject domain-specific math (LUT lookup,
// B-spline evaluation, or a pure logic rule) without the Transition knowing
// anything about the math itself.
// ─────────────────────────────────────────────────────────────────────────────

// Transition is a stateless actor that transforms tokens from input Places and puts them into output Places.
type Transition[T any] struct {
	// Name is used for logging to identify which actor produced which output.
	Name string

	// In is the upstream Place this Transition consumes tokens from.
	In *Place[T]

	// Out is the downstream Place this Transition deposits results into.
	Out *Place[T]

	// Logic is the injected domain function — the "guard" of the CPN transition.
	// It receives a payload T, transforms it, and returns a new T.
	// Examples of what Logic could be:
	//   - A fixed-point LUT lookup (int32 array read + bit-shift)
	//   - A B-spline evaluation (float64 math on weight vectors)
	//   - A pure routing decision (pass-through, filter, or fork)
	Logic func(T) T
}

// FireLoop is the goroutine entry point for a Transition.
// It runs an infinite loop: Take → Transform → Put.
//
// BEGINNER GO NOTE: This function is designed to be launched with `go`:
//
//	go myTransition.FireLoop()
//
// Once started, it blocks on `t.In.Take()` whenever the input channel is empty,
// consuming no CPU while waiting (Go's scheduler parks the goroutine).
// This is far more efficient than a polling loop using time.Sleep.
//
// To shut down a FireLoop cleanly, the caller would close the input channel
// (using `close(t.In.Queue)`), which causes `Take()` to return the zero value.
// A production implementation would add a context.Context check for graceful
// shutdown — see AGENTS.md for the project rule on context usage.
func (t *Transition[T]) FireLoop() {
	fmt.Printf("[%s] Booted and listening on Place '%s'...\n", t.Name, t.In.Name)

	for {
		// Step 1: AWAIT TOKEN — blocks here until input Place has work.
		// In CPN terminology: check the input place's marking (is there a token?).
		incoming := t.In.Take()

		// Step 2: EXECUTE MATH — zero interface overhead.
		// The compiler has already specialized Logic for this exact T.
		// There is no vtable lookup, no type assertion, no heap allocation
		// for the dispatch. This is the monomorphization advantage.
		resultPayload := t.Logic(incoming.Payload)

		// Step 3: PACKAGE AND FORWARD — preserve routing metadata from the
		// incoming token (ID, Priority) so the token's lineage is traceable
		// across the entire network without extra bookkeeping.
		outgoing := Envelope[T]{
			ID:       incoming.ID,
			Priority: incoming.Priority,
			Payload:  resultPayload,
		}

		// Step 4: DEPOSIT into output Place — may block if output is full (backpressure).
		t.Out.Put(outgoing)

		fmt.Printf("[%s] Token '%s' processed and forwarded to Place '%s'.\n",
			t.Name, incoming.ID, t.Out.Name)
	}
}
