package main

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// gradAccKey identifies one gradient accumulation bucket by TraceID and hidden node.
type gradAccKey struct {
	traceID     uint64
	hiddenIndex int
}

// gradAcc holds the partial gradient sum for one (TraceID, hiddenIndex) pair.
type gradAcc struct {
	sums     []float64 // [B] partial gradient sums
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

		B := len(tok.TraceIDs)
		if B == 0 {
			continue
		}

		if len(tok.Payload.Grads) != B {
			slog.Warn("GradFanInAggregator received token with invalid Grads length, skipping",
				"hiddenIndex", hiddenIndex, "batchID", tok.BatchID)
			continue
		}

		traceID := tok.TraceIDs[0]
		k := gradAccKey{traceID: traceID, hiddenIndex: tok.Payload.HiddenIndex}
		acc, exists := state[k]
		if !exists {
			acc = &gradAcc{
				sums:     make([]float64, B),
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			state[k] = acc
		}

		for b := 0; b < B; b++ {
			acc.sums[b] += tok.Payload.Grads[b]
		}
		acc.received++

		if acc.received == numInputs {
			outTok := Token[GradientPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: acc.traceIDs,
				Payload: GradientPayload{
					HiddenIndex: tok.Payload.HiddenIndex,
					Grads:       acc.sums,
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
