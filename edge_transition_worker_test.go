package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

func TestEdgeTransitionWorker_SplinePassThrough(t *testing.T) {
	// Use PassThroughEdgeBehaviour to avoid needing a real P_W actor.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	src := NewBroadcastPlace[ForwardPayload]("src", 4, 1)
	dst := NewPlace[ForwardPayload]("dst", 4)

	go src.Run(ctx)

	var wg sync.WaitGroup
	worker := NewEdgeTransitionWorker(0, 0, "test", NewPassThroughEdgeBehaviour())
	wg.Add(1)
	go worker.Run(ctx, src.Subscriber(0), nil, dst, nil, &wg)

	// Send one token.
	_ = src.Put(ctx, Token[ForwardPayload]{
		BatchID:  1,
		TraceIDs: []uint64{1},
		Payload: ForwardPayload{
			X: [][]float64{{0.5}},
			Y: [][]float64{{1.0}},
		},
	})

	got, _, _ := dst.Take(ctx)
	if got.Payload.X[0][0] != 0.5 {
		t.Errorf("PassThrough: expected 0.5, got %v", got.Payload.X[0][0])
	}

	src.Close()
	wg.Wait()
}

func TestEdgeTransitionWorker_ContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	src := NewBroadcastPlace[ForwardPayload]("src", 4, 1)
	dst := NewPlace[ForwardPayload]("dst", 4)
	go src.Run(ctx)

	var wg sync.WaitGroup
	worker := NewEdgeTransitionWorker(0, 0, "test", NewPassThroughEdgeBehaviour())
	wg.Add(1)
	go worker.Run(ctx, src.Subscriber(0), nil, dst, nil, &wg)

	cancel()

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()

	select {
	case <-done:
	case <-time.After(1 * time.Second):
		t.Fatal("worker did not stop within 1s after context cancellation")
	}
}
