package main

import (
	"context"
	"log/slog"
	"sync"
)

// EdgeTransitionWorker is a stateless CPN transition worker for any KAN
// forward edge. It handles all channel routing and delegates the computation
// (activation evaluation and weight update during backprop) to the injected
// EdgeBehaviour implementation.
//
// This replaces ForwardEdgeTransition and LutForwardEdgeTransition.
// To add a new edge type, implement EdgeBehaviour — no changes here.
type EdgeTransitionWorker struct {
	fromIndex int
	toIndex   int
	label     string
	behaviour EdgeBehaviour
}

// NewEdgeTransitionWorker constructs a worker for one KAN edge.
func NewEdgeTransitionWorker(
	fromIndex, toIndex int,
	label string,
	behaviour EdgeBehaviour,
) *EdgeTransitionWorker {
	slog.Info("EdgeTransitionWorker initialised",
		"label", label,
		"from", fromIndex,
		"to", toIndex,
		"type", behaviour.ForwardLabel(),
	)
	return &EdgeTransitionWorker{
		fromIndex: fromIndex,
		toIndex:   toIndex,
		label:     label,
		behaviour: behaviour,
	}
}

// Run executes the forward edge loop. It reads tokens from srcStream,
// evaluates the edge activation via the injected behaviour, and writes
// results to dstPlace and vaultBroadcast.
//
// Terminates when srcStream closes or ctx is cancelled.
func (w *EdgeTransitionWorker) Run(
	ctx context.Context,
	srcStream <-chan Token[ForwardPayload],
	pwReads chan<- WeightReadRequest,
	dstPlace *Place[ForwardPayload],
	vaultBroadcast *BroadcastPlace[ForwardPayload],
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	for {
		select {
		case <-ctx.Done():
			return
		case streamTok, ok := <-srcStream:
			if !ok {
				return
			}
			if len(streamTok.TraceIDs) == 0 ||
				len(streamTok.Payload.X) == 0 ||
				len(streamTok.Payload.Y) == 0 {
				continue
			}

			x := streamTok.Payload.X[0][0]
			traceID := streamTok.TraceIDs[0]

			phi, err := w.behaviour.Evaluate(x, pwReads)
			if err != nil {
				slog.Error("EdgeTransitionWorker evaluate failed",
					"label", w.label, "err", err)
				return
			}

			// Write vault copy for backprop (layer-2 edges only).
			if vaultBroadcast != nil {
				_ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
					BatchID:  streamTok.BatchID,
					TraceIDs: []uint64{traceID},
					Payload: ForwardPayload{
						X:              [][]float64{{x}},
						Y:              streamTok.Payload.Y,
						FeatureIndices: []int{w.fromIndex},
					},
				})
			}

			// Write activated output to downstream place.
			if dstPlace != nil {
				_ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
					BatchID:  streamTok.BatchID,
					TraceIDs: []uint64{traceID},
					Payload: ForwardPayload{
						X:              [][]float64{{phi}},
						Y:              streamTok.Payload.Y,
						FeatureIndices: []int{w.fromIndex},
					},
				})
			}
		}
	}
}
