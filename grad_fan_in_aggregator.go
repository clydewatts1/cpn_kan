package main

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// gradAccKey identifies one gradient accumulation bucket by BatchID and hidden node.
type gradAccKey struct {
	batchID     uint64
	hiddenIndex int
}

// gradAcc holds the partial gradient sum for one (BatchID, hiddenIndex) pair.
type gradAcc struct {
	sum      float64
	received int
	traceIDs []uint64
}

// RunGradFanInAggregator accumulates numInputs GradientToken contributions
// for each (BatchID, hiddenIndex) pair, sums them, and emits one
// Token[GradientPayload] per completed BatchID.
//
// This replaces the fan-in accumulation behaviour of P_Grad_GradientPlace.
// The fan-out (serving numConsumers layer-1 workers) is handled downstream
// by BroadcastPlace[GradientPayload].
//
// Shutdown: when the input place closes, the aggregator closes the output
// BroadcastPlace and returns. In-flight partial accumulators are abandoned
// (correct: an incomplete BatchID at shutdown means the network is draining).
func RunGradFanInAggregator(
	ctx context.Context,
	in *Place[GradientPayload],
	out *BroadcastPlace[GradientPayload],
	numInputs int,
	hiddenIndex int,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	state := make(map[gradAccKey]*gradAcc)
	emitted := 0

	slog.Info("GradFanInAggregator started",
		"hiddenIndex", hiddenIndex, "numInputs", numInputs)

	for {
		tok, ok, err := in.Take(ctx)
		if err != nil {
			slog.Info("GradFanInAggregator shutting down on context",
				"hiddenIndex", hiddenIndex, "reason", err)
			out.Close()
			return
		}
		if !ok {
			slog.Info("GradFanInAggregator shutting down on input close",
				"hiddenIndex", hiddenIndex)
			out.Close()
			return
		}

		// B=1 assertion — same constraint as FanInAggregator.
		// Update when the network supports B>1 throughout.
		if len(tok.TraceIDs) != 1 {
			slog.Error("GradFanInAggregator received B>1 token, not yet supported",
				"hiddenIndex", hiddenIndex,
				"batchID", tok.BatchID,
				"size", len(tok.TraceIDs))
			out.Close()
			return
		}

		if len(tok.Payload.Grads) == 0 {
			slog.Warn("GradFanInAggregator received token with empty Grads, skipping",
				"hiddenIndex", hiddenIndex, "batchID", tok.BatchID)
			continue
		}

		k := gradAccKey{batchID: tok.BatchID, hiddenIndex: tok.Payload.HiddenIndex}
		acc, exists := state[k]
		if !exists {
			acc = &gradAcc{
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			state[k] = acc
		}

		acc.sum += tok.Payload.Grads[0]
		acc.received++

		if acc.received == numInputs {
			outTok := Token[GradientPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: acc.traceIDs,
				Payload: GradientPayload{
					HiddenIndex: tok.Payload.HiddenIndex,
					Grads:       []float64{acc.sum},
				},
			}
			if err := out.Put(ctx, outTok); err != nil {
				slog.Info("GradFanInAggregator shutting down on output put",
					"hiddenIndex", hiddenIndex, "reason", err)
				return
			}
			delete(state, k)
			emitted++
			if totalExpected > 0 && emitted >= totalExpected {
				slog.Info("GradFanInAggregator completed all expected tokens",
					"hiddenIndex", hiddenIndex, "emitted", emitted)
				out.Close()
				return
			}
		}
	}
}
