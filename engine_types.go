// Package main — engine_types.go
//
// Generic CPN primitives: Token[T], Place[T], BroadcastPlace[T].
// These form the universal concurrency substrate for the CPN-KAN engine.
// All data flow through the network uses these types; domain-specific
// payload types are defined in payloads.go.
package main

import (
	"context"
	"fmt"
	"log/slog"
	"sync"
)

// Token is the universal carrier for the CPN data path.
//
// A scalar is a Token with len(TraceIDs)==1. A batch is a Token with
// len(TraceIDs)==N. The same code paths handle both — there is no
// separate "scalar mode" anywhere in the engine.
//
// The Payload type parameter T strongly types each arc in the net at
// compile time. The compiler monomorphises everything; there is zero
// interface dispatch overhead.
//
// IMMUTABILITY: A Token is logically immutable once published to a
// Place. Transitions that change a token's payload MUST allocate
// fresh slices for the new payload — never mutate the incoming one.
// Other goroutines may hold references.
type Token[T any] struct {
	BatchID  uint64
	TraceIDs []uint64
	Payload  T
}

// Size returns the number of samples in this token.
// For B=1 this is 1; for batched tokens it equals batch size.
func (t Token[T]) Size() int { return len(t.TraceIDs) }

// Place is a simple typed FIFO. It is the default Place implementation
// after the refactor — only places that own mutable state (P_W) remain
// as actor goroutines with their own protocols.
type Place[T any] struct {
	Name     string
	Queue    chan Token[T]
	Capacity int
	mu       sync.RWMutex
	closed   bool
}

// BroadcastPlace fans out each input token to N downstream subscribers.
// Every subscriber sees every token, in order.
//
// Passive version: Uses a mutex layout for real-time hot-swappable modifications
// and eliminates runtime.selectgo bottlenecks entirely.
//
// IMMUTABILITY: All subscribers receive the same Token[T] value.
// Tokens are logically immutable once published; subscribers MUST NOT
// mutate payload slices.
type BroadcastPlace[T any] struct {
	Name        string
	mu          sync.RWMutex
	subscribers []chan Token[T]
	capacity    int
	closed      bool
}

// NewPlace creates a named FIFO place with the requested channel capacity.
func NewPlace[T any](name string, capacity int) *Place[T] {
	return &Place[T]{
		Name:     name,
		Queue:    make(chan Token[T], capacity),
		Capacity: capacity,
		closed:   false,
	}
}

// NewBroadcastPlace constructs a passive fan-out place.
func NewBroadcastPlace[T any](name string, capacity, numSubscribers int) *BroadcastPlace[T] {
	if numSubscribers < 1 {
		panic(fmt.Sprintf("BroadcastPlace %s: numSubscribers must be >= 1", name))
	}
	bp := &BroadcastPlace[T]{
		Name:        name,
		capacity:    capacity,
		subscribers: make([]chan Token[T], numSubscribers),
		closed:      false,
	}
	for i := range bp.subscribers {
		// Crucial: The capacity buffer decouples the transitions and prevents blocking
		bp.subscribers[i] = make(chan Token[T], capacity)
	}
	return bp
}

// Subscriber returns a read-only channel for subscriber i.
func (bp *BroadcastPlace[T]) Subscriber(i int) <-chan Token[T] {
	bp.mu.RLock()
	defer bp.mu.RUnlock()
	return bp.subscribers[i]
}

// NumSubscribers returns the configured subscriber count.
func (bp *BroadcastPlace[T]) NumSubscribers() int {
	bp.mu.RLock()
	defer bp.mu.RUnlock()
	return len(bp.subscribers)
}

// Put distributes a token instantly on the caller's goroutine.
// It applies natural backpressure if a specific subscriber's buffer is full.
func (bp *BroadcastPlace[T]) Put(ctx context.Context, tok Token[T]) error {
	bp.mu.RLock()
	defer bp.mu.RUnlock()

	// Anti-pattern fix: Prevent panics by rejecting tokens if the place is already closed.
	if bp.closed {
		return SentinelErrNetworkClosed
	}

	// Check context cancellation once before broadcasting
	if err := ctx.Err(); err != nil {
		return err
	}

	// ⚡ Naked send bypasses runtime.selectgo completely
	for _, sub := range bp.subscribers {
		sub <- tok
	}
	return nil
}

// Run is a dummy stub for the passive Place.
// It prevents compilation errors if existing topology code still calls `go bp.Run(ctx)`.
// It simply blocks until the context is cancelled, costing zero CPU.
func (bp *BroadcastPlace[T]) Run(ctx context.Context) {
	<-ctx.Done()
}

// Close safely shuts down all subscriber channels under a write lock.
func (bp *BroadcastPlace[T]) Close() {
	bp.mu.Lock()
	defer bp.mu.Unlock()

	// Anti-pattern fix: Make Close() idempotent to prevent double-close panics.
	if bp.closed {
		return
	}
	bp.closed = true

	for _, sub := range bp.subscribers {
		close(sub)
	}
}

// SwapSubscriber demonstrates how to hot-swap a topology path at runtime.
// The write-lock ensures tokens are not pushed while the swap occurs.
func (bp *BroadcastPlace[T]) SwapSubscriber(i int, newTarget chan Token[T]) {
	bp.mu.Lock()
	defer bp.mu.Unlock()

	// Anti-pattern fix: If swapped while shutting down, close the new target to maintain state.
	if bp.closed {
		close(newTarget)
		return
	}

	close(bp.subscribers[i])
	bp.subscribers[i] = newTarget
}

// Put deposits a token. Blocks if the buffer is full — natural backpressure.
func (p *Place[T]) Put(ctx context.Context, tok Token[T]) error {
	p.mu.RLock()
	if p.closed {
		p.mu.RUnlock()
		return SentinelErrNetworkClosed
	}
	p.mu.RUnlock() // Unlock before blocking channel send to prevent RWMutex deadlocks

	select {
	case <-ctx.Done():
		return ctx.Err()
	case p.Queue <- tok:
		return nil
	}
}

// Take pulls the next token. Blocks until one arrives or context is cancelled.
// Returns (zero, false) when the queue is closed and drained.
func (p *Place[T]) Take(ctx context.Context) (Token[T], bool, error) {
	select {
	case <-ctx.Done():
		var zero Token[T]
		return zero, false, ctx.Err()
	case tok, ok := <-p.Queue:
		return tok, ok, nil
	}
}

// Close shuts the inbound queue. Downstream Take will drain remaining
// tokens then return ok=false.
func (p *Place[T]) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.closed {
		return
	}
	p.closed = true
	close(p.Queue)
}

// EdgeTransition is a stateless worker that maps Token[T] → Token[T]
// via an injected Logic function. Used for transitions that do not
// change the payload type (e.g. normalisation passes).
//
// For transitions that change payload type (forward → error, etc.),
// use a free function with MapToken instead.
type EdgeTransition[T any] struct {
	Name  string
	In    *Place[T]
	Out   *Place[T]
	Logic func(Token[T]) Token[T]
}

// Run is the goroutine entry point.
// Call: go edge.Run(ctx, wg)
//
// Loop terminates when:
//   - ctx is cancelled, OR
//   - In.Queue is closed and drained.
func (e *EdgeTransition[T]) Run(ctx context.Context, wg *sync.WaitGroup) {
	defer wg.Done()
	for {
		tok, ok, err := e.In.Take(ctx)
		if err != nil {
			slog.Info("edge shutting down", "edge", e.Name, "reason", err)
			return
		}
		if !ok {
			slog.Info("edge shutting down", "edge", e.Name, "reason", "input closed")
			return
		}
		if err := e.Out.Put(ctx, e.Logic(tok)); err != nil {
			slog.Info("edge shutting down", "edge", e.Name, "reason", err)
			return
		}
	}
}

// MapToken transforms a Token of one payload type to a Token of another,
// preserving BatchID and TraceIDs. This is the canonical way for a
// transition to change payload type.
//
// Example:
//
//	errTok := MapToken(predTok, func(p ForwardPayload) ErrorPayload {
//	    return ErrorPayload{Errors: computeErrors(p.Y, ...)}
//	})
func MapToken[T, U any](tok Token[T], f func(T) U) Token[U] {
	return Token[U]{
		BatchID:  tok.BatchID,
		TraceIDs: tok.TraceIDs, // safe to share — TraceIDs is logically immutable
		Payload:  f(tok.Payload),
	}
}

// MustPut is a convenience wrapper for places where context cancellation
// is impossible (e.g. inside Logic functions that are not goroutine entry
// points). Use sparingly — prefer the ctx-aware Put.
func (p *Place[T]) MustPut(tok Token[T]) {
	p.Queue <- tok
}

// SentinelErrNetworkClosed indicates the network has shut down cleanly.
//
//nolint:revive // Keep name as specified by the Phase 1 contract.
var SentinelErrNetworkClosed = fmt.Errorf("network closed")
