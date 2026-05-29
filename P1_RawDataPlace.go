package main

// P1_RawDataPlace.go — Batched Raw Data Place
//
// WHAT CHANGED vs the previous implementation:
//   Before: P1_RawDataPlace was a goroutine actor with an internal vault ([]RawData)
//           and a two-channel protocol (ingress chan RawData, requests chan RawTokenRequest).
//           It served one RawData scalar token per RawTokenRequest.
//
//   After:  P1_RawDataPlace is now a *DataPlace[KanBatch] — a thin, generic,
//           buffered channel wrapper. The vault logic is gone because we no longer
//           need to hold back individual tokens waiting for request messages.
//           T1 pushes whole batches into the channel buffer; T2 drains them.
//           Backpressure is handled naturally by the channel buffer capacity.
//
// WHY remove the vault goroutine?
//   The original vault existed to implement a pull-based protocol:
//     T2 → (RawTokenRequest) → P1 → (*RawData) → T2
//   This required two channel round-trips per row.
//
//   With batching, T1 pushes batches EAGERLY into a buffered channel.
//   T2 pulls batches EAGERLY and fans them out. The synchronization is now
//   entirely handled by the channel buffer — no extra goroutine, no request
//   messages, no vault slice allocations.
//
// BEGINNER GO NOTE: NewDataPlace[KanBatch]("P1_RawData", capacity) calls the
// generic constructor defined in engine_types.go. The Go compiler generates a
// concrete DataPlace that uses KanBatch everywhere T appears. The result is
// functionally equivalent to writing the struct by hand for KanBatch, but
// without the code duplication.

// NewP1RawDataPlace constructs the P1 ingestion buffer.
//
// capacity controls how many KanBatch tokens P1 can hold before T1 blocks.
// With batchSize=256, a capacity of 10 means P1 can buffer up to 2560 rows
// before the CSV reader is paused — a useful guard against a fast disk and a
// slow network of edge workers.
func NewP1RawDataPlace(capacity int) *DataPlace[KanBatch] {
	place := NewDataPlace[KanBatch]("P1_RawData", capacity)
	logf("[P1: Raw Data Place] Booted. Channel buffer capacity: %d batches.\n", capacity)
	return place
}