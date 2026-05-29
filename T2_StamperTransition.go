package main

// T2_StamperTransition.go — Batch Fan-Out Bridge
//
// T2 is the bridge between the new generic batched path and the existing
// scalar backpropagation path. It is the ONLY place in the engine where
// a DataEnvelope[KanBatch] is unpacked into individual concrete Envelope tokens.
//
// WHAT CHANGED vs the previous implementation:
//   Before: T2 pulled one *RawData at a time from P1 via a pull-based
//           RawTokenRequest protocol, stamped it with one TraceID, and pushed
//           one Envelope into S2.
//           Input:  chan<- RawTokenRequest  (pull protocol to P1 goroutine)
//           Output: one Envelope per CSV row
//
//   After:  T2 pulls one DataEnvelope[KanBatch] at a time from *DataPlace[KanBatch].
//           For each item inside the batch it generates a unique TraceID and
//           emits one concrete Envelope into S2 — exactly as before.
//           Input:  *DataPlace[KanBatch]   (generic channel wrapper for P1)
//           Output: one Envelope per sample (BatchCount Envelopes per batch)
//
// WHY keep the scalar Envelope output?
//   Everything downstream of T2 (S2_SmartPlace, S3_SharedFeaturePlace, all
//   ForwardEdgeTransitions, BackpropEdgeTransitions, P_W, P_Loss, P_Grad)
//   relies on per-sample TraceIDs for the two-phase peek/consume protocol.
//   Changing the downstream token type would require rewriting all those files.
//   T2 absorbs the batch→scalar conversion so the rest of the engine is unchanged.
//
// BEGINNER GO NOTE:
//   sync/atomic.AddUint64(&counter, 1) is an atomic increment — it is safe to
//   call from a single goroutine AND from multiple goroutines simultaneously
//   without a mutex. We use it here even though T2 is a single goroutine because
//   it establishes a good pattern and costs nothing in the single-goroutine case.

import (
	"sync"
	"sync/atomic"
)

// T2_StamperTransition drains batches from P1 and fans each sample out as a
// stamped Envelope into S2.
//
// Parameters:
//   p1Place   — the generic batched ingestion place (*DataPlace[KanBatch]).
//               T2 calls p1Place.Take() to receive whole KanBatch tokens.
//   s2Ingress — write-only channel into S2 (P2_SmartPlace).
//               T2 sends one concrete Envelope per sample in each batch.
//   wg        — WaitGroup so main.go knows when all samples have been stamped.
func T2_StamperTransition(
	p1Place *DataPlace[KanBatch],
	s2Ingress chan<- Envelope,
	wg *sync.WaitGroup,
) {
	// Signal the WaitGroup when T2 finishes so main.go's wg.Wait() can proceed.
	// defer runs this even if T2 exits early due to an empty/closed P1.
	defer wg.Done()

	// globalTraceID is our monotonically increasing sample counter.
	// atomic.AddUint64 returns the NEW value after incrementing, so we start
	// at 0 and the first sample receives TraceID 1.
	var globalTraceID uint64 = 0

	logln("[T2: Stamper] Worker started. Draining P1 batches...")

	// ── Main fan-out loop ────────────────────────────────────────────────────
	// Each iteration of this loop:
	//   1. Takes one KanBatch token from P1 (blocks if P1 is empty).
	//   2. Iterates over BatchCount samples in the batch.
	//   3. Emits one Envelope per sample into S2.
	//
	// The loop ends when P1's channel is closed AND drained. At that point
	// Take() returns the zero-value DataEnvelope[KanBatch] with BatchCount == 0.
	// We detect this by checking whether the channel is closed via a range loop.
	for batchEnv := range p1Place.Queue {
		batch := batchEnv.Payload

		if batch.BatchCount == 0 {
			// Safety guard: skip pathologically empty batches (should not occur
			// in normal operation, but a zero-row flush at EOF is possible if
			// T1 flushes before reading any rows from the file).
			continue
		}

		logf("[T2: Stamper] Received batch of %d samples from P1. Fanning out...\n", batch.BatchCount)

		// ── Fan-out: one Envelope per sample ────────────────────────────────
		for i := 0; i < batch.BatchCount; i++ {
			// Assign a globally unique, monotonically increasing TraceID.
			// atomic.AddUint64 is safe across goroutines; here it also gives
			// us a happens-before guarantee on the TraceID value.
			newID := atomic.AddUint64(&globalTraceID, 1)

			// Construct the concrete Envelope using the original struct from
			// core_structures.go. The downstream network (S2, S3, T4, T5, T7)
			// consumes this type unchanged.
			//
			// BEGINNER GO NOTE: batch.X[i] is a slice — assigning it to
			// fatToken.X does NOT copy the underlying array. Both point to the
			// same memory. This is safe here because:
			//   a. T2 does not modify batch.X[i] after this point.
			//   b. The downstream Envelope consumer (S2) reads X, does not write.
			//   c. T1 allocated a fresh batch.X after flushing, so no T1/T2 race.
			fatToken := Envelope{
				TraceID:        newID,
				FeatureIndices: nil,  // not yet split — the whole feature vector
				X:              batch.X[i],
				Y:              []float64{batch.Y[i]},
			}

			logf("[T2: Stamper] Stamped TraceID %d → X=%v\n", fatToken.TraceID, fatToken.X)

			// Push the scalar token into S2 (P2_SmartPlace ingress channel).
			s2Ingress <- fatToken
		}
	}

	// P1's channel has been closed and fully drained.
	logln("[T2: Stamper] P1 channel closed and drained. Shutting down.")
}