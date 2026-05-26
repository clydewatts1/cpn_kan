package main

// payloads.go — Concrete Payload Types for the cpn_kan Network
//
// This file defines the domain-specific structs that flow through the generic
// DataEnvelope[T] / DataPlace[T] primitives defined in engine_types.go.
//
// Separation of concerns:
//   engine_types.go  — HOW tokens move (generic plumbing)
//   payloads.go      — WHAT tokens carry (domain data)
//
// Adding a new subnet (e.g., weather data, test telemetry) means adding a new
// struct here and calling NewDataPlace[YourNewType](...) in main.go.
// The compiler monomorphizes the rest automatically.

// ─────────────────────────────────────────────────────────────────────────────
// KanBatch — Vectorized Micro-Batch for Ingestion
//
// A single KanBatch token replaces N individual RawData tokens in the P1
// channel, reducing channel round-trips from the CSV loader by a factor of N.
//
// Layout: row-major.
//   X[batchIdx][featureIdx]  — input features for each sample in the batch
//   Y[batchIdx]              — target output value for each sample
//   BatchCount               — number of active rows (may be < cap of X and Y
//                              on the final partial flush at end-of-file)
//
// IMMUTABILITY RULE: Any Transition or goroutine that processes a KanBatch
// must allocate fresh slices for its output. Never append to or overwrite
// the incoming X or Y slices — other goroutines may hold references to them.
//
// BEGINNER GO NOTE: [][]float64 is a "slice of slices" (a 2D jagged array).
// X[0] holds all features for the first sample: [feature0, feature1, ...].
// X[1] holds all features for the second sample, and so on.
// Each inner slice is separately allocated by the CSV loader, so they are
// safe to read concurrently once the batch is sealed and sent into the channel.
// ─────────────────────────────────────────────────────────────────────────────
type KanBatch struct {
	// X holds the input feature vectors, one per sample in the batch.
	// X[i] is the full feature vector for sample i.
	X [][]float64

	// Y holds the target output values, one per sample in the batch.
	// Y[i] is the expected output for sample i.
	Y []float64

	// BatchCount is the number of valid (filled) entries in X and Y.
	// On a full flush this equals the configured batch size.
	// On the final end-of-file flush this may be less — always use BatchCount
	// as the loop bound, not len(X) or len(Y).
	BatchCount int
}
