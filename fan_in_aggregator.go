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
	partial  T
	received int
	y        []float64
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
	emitted := 0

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

		// B=1 assumption — explicit. See SESSION_C_1_DESIGN.md §4.7.
		// When the network later supports B>1 throughout, this transition
		// will be updated to combine contributions elementwise across
		// the batch dimension.
		if len(tok.TraceIDs) != 1 {
			slog.Error("FanInAggregator received B>1 token, not yet supported",
				"hiddenIndex", hiddenIndex,
				"batchID", tok.BatchID,
				"size", len(tok.TraceIDs))
			out.Close()
			return
		}

		acc, exists := state[tok.BatchID]
		if !exists {
			acc = &fanInAccumulator[T]{
				partial:  strategy.Identity(),
				y:        slices.Clone(tok.Payload.Y),
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			state[tok.BatchID] = acc
		}

		// Single-sample, single-feature contribution.
		// tok.Payload.X is [B][1] for a feature-edge output; with B=1 we
		// take tok.Payload.X[0][0].
		if len(tok.Payload.X) == 0 || len(tok.Payload.X[0]) == 0 {
			slog.Warn("FanInAggregator received token with empty X, skipping",
				"hiddenIndex", hiddenIndex, "batchID", tok.BatchID)
			continue
		}
		contribution := T(tok.Payload.X[0][0])
		acc.partial = strategy.Combine(acc.partial, contribution)
		acc.received++

		if acc.received == numInputs {
			final := strategy.Finalise(acc.partial, numInputs)
			outTok := Token[ForwardPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: acc.traceIDs,
				Payload: ForwardPayload{
					X:              [][]float64{{float64(final)}},
					Y:              acc.y,
					FeatureIndices: []int{hiddenIndex},
				},
			}
			if err := out.Put(ctx, outTok); err != nil {
				slog.Info("FanInAggregator shutting down on output put",
					"hiddenIndex", hiddenIndex, "reason", err)
				return
			}
			delete(state, tok.BatchID)
			emitted++
			if totalExpected > 0 && emitted >= totalExpected {
				slog.Info("FanInAggregator completed all expected tokens",
					"hiddenIndex", hiddenIndex, "emitted", emitted)
				out.Close()
				return
			}
		}
	}
}
