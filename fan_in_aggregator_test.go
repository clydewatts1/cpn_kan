package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

// helper: build a single-feature contribution token.
func makeContribution(batchID, traceID uint64, featureIdx int, x float64) Token[ForwardPayload] {
	return Token[ForwardPayload]{
		BatchID:  batchID,
		TraceIDs: []uint64{traceID},
		Payload: ForwardPayload{
			X:              [][]float64{{x}},
			Y:              []float64{0.5},
			FeatureIndices: []int{featureIdx},
		},
	}
}

func TestFanInAggregator_SingleInput(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 1, 0, 0, SumStrategy[float64]{}, &wg)

	if err := in.Put(ctx, makeContribution(1, 1, 0, 3.14)); err != nil {
		t.Fatalf("put failed: %v", err)
	}

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	if len(got.Payload.X) != 1 || len(got.Payload.X[0]) != 1 || got.Payload.X[0][0] != 3.14 {
		t.Errorf("X = %v, want [[3.14]]", got.Payload.X)
	}
	if len(got.Payload.FeatureIndices) != 1 || got.Payload.FeatureIndices[0] != 0 {
		t.Errorf("FeatureIndices = %v, want [0]", got.Payload.FeatureIndices)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_ThreeInputsSummedCorrectly(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 3, 0, 0, SumStrategy[float64]{}, &wg)

	// Three contributions for BatchID 1: 0.1 + 0.2 + 0.3 = 0.6 (modulo fp error)
	_ = in.Put(ctx, makeContribution(1, 1, 0, 0.1))
	_ = in.Put(ctx, makeContribution(1, 1, 1, 0.2))
	_ = in.Put(ctx, makeContribution(1, 1, 2, 0.3))

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	want := 0.6
	tol := 1e-9
	if diff := got.Payload.X[0][0] - want; diff > tol || diff < -tol {
		t.Errorf("sum = %v, want %v (tol %v)", got.Payload.X[0][0], want, tol)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_TwoBatchesInterleaved(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 8)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 8, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 2, 0, 0, SumStrategy[float64]{}, &wg)

	// Interleave contributions for BatchID 1 (sum=3.0) and BatchID 2 (sum=7.0)
	_ = in.Put(ctx, makeContribution(1, 1, 0, 1.0))
	_ = in.Put(ctx, makeContribution(2, 2, 0, 3.0))
	_ = in.Put(ctx, makeContribution(1, 1, 1, 2.0)) // completes BatchID 1
	_ = in.Put(ctx, makeContribution(2, 2, 1, 4.0)) // completes BatchID 2

	// Read both outputs (order should match completion order)
	got1 := <-out.Subscriber(0)
	got2 := <-out.Subscriber(0)

	if got1.BatchID != 1 || got1.Payload.X[0][0] != 3.0 {
		t.Errorf("first emit: BatchID=%d X=%v, want 1 [[3.0]]", got1.BatchID, got1.Payload.X)
	}
	if got2.BatchID != 2 || got2.Payload.X[0][0] != 7.0 {
		t.Errorf("second emit: BatchID=%d X=%v, want 2 [[7.0]]", got2.BatchID, got2.Payload.X)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_BatchSizeGreaterThanOneRejected(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 1, 0, 0, SumStrategy[float64]{}, &wg)

	// Send a B=2 token — should be rejected and trigger shutdown.
	bad := Token[ForwardPayload]{
		BatchID:  1,
		TraceIDs: []uint64{1, 2},
		Payload: ForwardPayload{
			X:              [][]float64{{1.0}, {2.0}},
			Y:              []float64{0.5, 0.6},
			FeatureIndices: []int{0},
		},
	}
	_ = in.Put(ctx, bad)

	// Subscriber channel should close because the aggregator called out.Close().
	_, stillOpen := <-out.Subscriber(0)
	if stillOpen {
		t.Errorf("subscriber channel still open; aggregator should have shut down")
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_ContextCancellationStopsAggregator(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 3, 0, 0, SumStrategy[float64]{}, &wg)

	cancel()

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		// success
	case <-time.After(1 * time.Second):
		t.Fatal("aggregator did not stop within 1s after context cancellation")
	}
}
