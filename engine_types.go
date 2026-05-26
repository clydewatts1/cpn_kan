package main

// engine_types.go — Generic Primitives for the Cosaint / cpn_kan Forward Data Path
//
// These types are ADDITIVE. They live alongside the existing concrete Envelope,
// Place-goroutines and request-reply channels WITHOUT replacing them.
//
// Which types live here vs core_structures.go?
//
//   core_structures.go  — concrete protocol messages: Envelope, TokenRequest,
//                         WeightReadRequest, WeightUpdateRequest, ErrorToken, etc.
//                         These own the two-phase commit protocol and backprop path.
//
//   engine_types.go     — generic FIFO pipes: DataEnvelope[T], DataPlace[T],
//                         EdgeTransition[T].  These own the forward data-flow path.
//
// BEGINNER GO NOTE: The [T any] syntax is a "type parameter". When you write
// NewDataPlace[KanBatch]("P1", 100), the Go 1.26 compiler produces a concrete
// struct that uses KanBatch everywhere T appears. This process is called
// "monomorphization" — the compiler writes the typed code for you so there is
// zero interface overhead (no boxing, no heap allocations for dispatch).

// ─────────────────────────────────────────────────────────────────────────────
// 1. DATA ENVELOPE
//
// DataEnvelope[T] is the carrier token for the generic forward data path.
// It deliberately preserves TraceID (uint64, same type as the existing Envelope)
// so that when T2_StamperTransition fans out batches into individual scalar
// Envelopes it can copy the same TraceID without a type conversion.
//
// Why not reuse the existing Envelope?
//   The existing Envelope stores X []float64 and Y []float64 directly.
//   A generic Envelope would require changing every field access in 20+ files.
//   DataEnvelope[T] is a clean addition that owns the new batched path only.
// ─────────────────────────────────────────────────────────────────────────────
type DataEnvelope[T any] struct {
	// TraceID is a unique identifier stamped by T2 after fan-out.
	// For batch tokens arriving at T2, TraceID is set to 0 and is assigned
	// per-sample during fan-out.
	TraceID uint64

	// Priority allows future reptilian-override routing.
	//   0 = Standard forward-pass token
	//   1 = High-priority override (reserved for future use)
	Priority int

	// Payload is the strongly-typed data this token carries.
	// The compiler generates a dedicated struct for whatever T is — no interface{}.
	Payload T
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. DATA PLACE
//
// DataPlace[T] is a simple, stateless FIFO channel wrapper.
// It is appropriate for pipeline stages where NO two-phase commit or internal
// vault is needed (i.e., the place does not need to "peek" without consuming).
//
// DO NOT use DataPlace[T] as a replacement for the actor-based Places:
//   P_W_SplineWeightPlace  — needs weight snapshots and GridExtendRequests
//   P_Loss_LossPlace       — needs peek/consume for concurrent T7 workers
//   P_Grad_GradientPlace   — needs peek/consume for gradient fan-in
//   P4_AggregationPlace    — needs fan-in accumulation per TraceID
//   P_H_HiddenPlace        — needs peek/consume per TraceID
//
// DataPlace[T] is currently used for:
//   P1_RawDataPlace → replaced by *DataPlace[KanBatch] (see P1_RawDataPlace.go)
//
// BEGINNER GO NOTE: make(chan DataEnvelope[T], capacity) creates a buffered channel.
// A buffered channel can hold `capacity` tokens without the sender blocking.
// This is the backpressure knob: a full channel pauses T1 without any lock code.
// ─────────────────────────────────────────────────────────────────────────────
type DataPlace[T any] struct {
	// Name is used in logs and diagnostics to identify which place produced output.
	Name string

	// Queue is the underlying buffered channel. All tokens flow through here.
	Queue chan DataEnvelope[T]

	// Capacity records the channel buffer size for observability and tuning.
	Capacity int
}

// NewDataPlace constructs and initializes a named, buffered DataPlace.
//
// Parameters:
//   name     — human-readable label, e.g., "P1_RawData"
//   capacity — channel buffer depth; tune this for throughput vs memory trade-off
func NewDataPlace[T any](name string, capacity int) *DataPlace[T] {
	return &DataPlace[T]{
		Name:     name,
		Queue:    make(chan DataEnvelope[T], capacity),
		Capacity: capacity,
	}
}

// Put deposits a token into the Place's buffer.
// If the buffer is full this call blocks the caller goroutine, providing
// natural backpressure without any explicit lock or mutex.
func (p *DataPlace[T]) Put(env DataEnvelope[T]) {
	p.Queue <- env
}

// Take removes and returns the next token from the Place's buffer.
// If the buffer is empty this call blocks until a producer adds a token.
// This is the CPN "firing precondition": a transition fires only when its
// input place holds a token.
func (p *DataPlace[T]) Take() DataEnvelope[T] {
	return <-p.Queue
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. EDGE TRANSITION
//
// EdgeTransition[T] is a stateless, generic goroutine actor.
// It loops forever: Take → Logic(payload) → Put.
//
// The `Logic func(T) T` field is a first-class function (a function stored as
// a value). This is how domain-specific math (B-spline evaluation, LUT lookup,
// normalization, etc.) is injected without the Transition knowing anything
// about the math. The Transition owns ONLY the channel routing.
//
// CRITICAL IMMUTABILITY RULE:
// The Logic function MUST allocate a new T for its return value.
// It must NEVER mutate the incoming Payload in place. Concurrent edge goroutines
// may be reading from the same upstream batch; an in-place mutation would
// cause a data race with zero compile-time warning.
//
// BEGINNER GO NOTE: This goroutine is started with `go edge.FireLoop()`.
// Once running it parks on `t.In.Take()` whenever the input channel is empty,
// consuming zero CPU while waiting. Go's scheduler handles this automatically.
// ─────────────────────────────────────────────────────────────────────────────
type EdgeTransition[T any] struct {
	// Name identifies this actor in logs.
	Name string

	// In is the upstream DataPlace this transition consumes tokens from.
	In *DataPlace[T]

	// Out is the downstream DataPlace this transition deposits results into.
	Out *DataPlace[T]

	// Logic is the injected domain function.
	// It receives an immutable payload, computes a result, and returns a NEW value.
	// Examples:
	//   - KanBatch normalization (scale []float64 values to [0,1])
	//   - Batch pre-processing (mean subtraction, unit-variance scaling)
	//   - Future: vectorized B-spline evaluation over a whole batch
	Logic func(T) T
}

// FireLoop is the goroutine entry point for an EdgeTransition.
// Call it with: go myEdge.FireLoop()
//
// The loop is intentionally infinite. To shut it down cleanly in production,
// close the input DataPlace's Queue channel — Take() will return the zero value
// of T, which the Logic function should handle as a shutdown signal.
// A production implementation would also accept a context.Context for graceful
// cancellation (per the AGENTS.md project rule).
func (t *EdgeTransition[T]) FireLoop() {
	for {
		// Step 1: Block until the upstream place has a token.
		incoming := t.In.Take()

		// Step 2: Run the injected math with zero interface overhead.
		// The compiler has already generated a concrete version of Logic for this T.
		resultPayload := t.Logic(incoming.Payload)

		// Step 3: Forward the result, preserving routing metadata.
		t.Out.Put(DataEnvelope[T]{
			TraceID:  incoming.TraceID,
			Priority: incoming.Priority,
			Payload:  resultPayload,
		})
	}
}
