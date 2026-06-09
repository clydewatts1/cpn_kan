package main

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// fanInAccumulator holds the partial aggregate for one BatchID while
// the transition waits for all numInputs contributions to arrive.
type fanInAccumulator[T Numeric] struct {
	partial  []T // [B] partial sums, one per sample in the batch
	received int
	y        [][]float64
	traceIDs []uint64
}

// RunFanInAggregator consumes Token[ForwardPayload] inputs and emits one
// aggregated Token[ForwardPayload] per BatchID once numInputs contributions
// have been received for that BatchID.
//
// The aggregation rule is parameterised by the strategy type S, which
// monomorphises at compile time — zero interface-dispatch overhead in
// the inner loop.
//
// One goroutine per hidden node — call this once per P_H location.
//
// Shutdown: when the input place closes, the transition closes the
// output BroadcastPlace and returns. Any in-flight partial accumulators
// are abandoned (this is correct: an incomplete BatchID at shutdown
// means the network is draining and downstream readers are also closing).
//
// See SESSION_C_1_DESIGN.md Sections 4.5–4.7 for the design rationale.
func RunFanInAggregator[T Numeric, S AggregationStrategy[T]](
	ctx context.Context,
	in *Place[ForwardPayload],
	out *BroadcastPlace[ForwardPayload],
	numInputs int,
	hiddenIndex int,
	totalExpected int,
	strategy S,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	state := make(map[uint64]*fanInAccumulator[T])
	ready := make(map[uint64]*fanInAccumulator[T])
	emitted := 0
	expectedID := uint64(1)

	slog.Info("FanInAggregator started",
		"hiddenIndex", hiddenIndex, "numInputs", numInputs)

	for {
		tok, ok, err := in.Take(ctx)
		if err != nil {
			slog.Info("FanInAggregator shutting down on context",
				"hiddenIndex", hiddenIndex, "reason", err)
			out.Close()
			return
		}
		if !ok {
			slog.Info("FanInAggregator shutting down on input close",
				"hiddenIndex", hiddenIndex)
			out.Close()
			return
		}

		traceID := tok.TraceIDs[0]
		B := len(tok.TraceIDs)
		if B == 0 {
			continue
		}

		acc, exists := state[traceID]
		if !exists {
			acc = &fanInAccumulator[T]{
				partial:  make([]T, B),
				y:        slices.Clone(tok.Payload.Y),
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			// Initialise each partial sum with Identity.
			for b := 0; b < B; b++ {
				acc.partial[b] = strategy.Identity()
			}
			state[traceID] = acc
		}

		if len(tok.Payload.X) != B || len(tok.Payload.X[0]) == 0 {
			slog.Warn("FanInAggregator received token with invalid X shape, skipping",
				"hiddenIndex", hiddenIndex, "traceID", traceID)
			continue
		}

		// Accumulate contribution for each sample in the batch.
		for b := 0; b < B; b++ {
			contrib := T(tok.Payload.X[b][0])
			acc.partial[b] = strategy.Combine(acc.partial[b], contrib)
		}
		acc.received++

		if acc.received == numInputs {
			ready[traceID] = acc
			delete(state, traceID)

			// Drain any ready tokens in strict order
			for {
				if rAcc, ok := ready[expectedID]; ok {
					bReady := len(rAcc.traceIDs)
					outX := make([][]float64, bReady)
					for b := 0; b < bReady; b++ {
						final := strategy.Finalise(rAcc.partial[b], numInputs)
						outX[b] = []float64{float64(final)}
					}
					outTok := Token[ForwardPayload]{
						BatchID:  rAcc.traceIDs[0], // Note: BatchID doesn't matter much for unbatched, but we preserve traceID
						TraceIDs: rAcc.traceIDs,
						Payload: ForwardPayload{
							X:              outX,
							Y:              rAcc.y,
							FeatureIndices: []int{hiddenIndex},
						},
					}
					if err := out.Put(ctx, outTok); err != nil {
						slog.Info("FanInAggregator shutting down on output put",
							"hiddenIndex", hiddenIndex, "reason", err)
						return
					}
					delete(ready, expectedID)
					emitted++
					expectedID += uint64(bReady)

					if totalExpected > 0 && emitted >= totalExpected {
						slog.Info("FanInAggregator completed all expected tokens",
							"hiddenIndex", hiddenIndex)
						out.Close()
						return
					}
				} else {
					break
				}
			}
		}
	}
}
