package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

func makeGradToken(batchID, traceID uint64, hiddenIndex int, grad float64) Token[GradientPayload] {
	return Token[GradientPayload]{
		BatchID:  batchID,
		TraceIDs: []uint64{traceID},
		Payload: GradientPayload{
			HiddenIndex: hiddenIndex,
			Grads:       []float64{grad},
		},
	}
}

func TestGradFanInAggregator_SingleInput(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 1, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.5))

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	if got.Payload.Grads[0] != 0.5 {
		t.Errorf("Grads[0] = %v, want 0.5", got.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_TwoInputsSummed(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.3))
	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.7))

	got := <-out.Subscriber(0)
	tol := 1e-9
	diff := got.Payload.Grads[0] - 1.0
	if diff > tol || diff < -tol {
		t.Errorf("sum = %v, want 1.0", got.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_MultipleBatchIDs(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 8)
	out := NewBroadcastPlace[GradientPayload]("test_out", 8, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.1))
	_ = in.Put(ctx, makeGradToken(2, 2, 0, 0.4))
	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.9)) // completes BatchID 1
	_ = in.Put(ctx, makeGradToken(2, 2, 0, 0.6)) // completes BatchID 2

	got1 := <-out.Subscriber(0)
	got2 := <-out.Subscriber(0)

	tol := 1e-9
	if d := got1.Payload.Grads[0] - 1.0; d > tol || d < -tol {
		t.Errorf("BatchID 1 sum = %v, want 1.0", got1.Payload.Grads[0])
	}
	if d := got2.Payload.Grads[0] - 1.0; d > tol || d < -tol {
		t.Errorf("BatchID 2 sum = %v, want 1.0", got2.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_ContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	cancel()

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()

	select {
	case <-done:
	case <-time.After(1 * time.Second):
		t.Fatal("aggregator did not stop within 1s after context cancellation")
	}
}
