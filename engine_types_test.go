package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

func TestBroadcastPlaceDeliversToAllSubscribers(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	bp := NewBroadcastPlace[ForwardPayload]("test", 4, 3)
	go bp.Run(ctx)

	tok := Token[ForwardPayload]{
		BatchID:  1,
		TraceIDs: []uint64{1, 2, 3},
		Payload: ForwardPayload{
			X: [][]float64{{0.1}, {0.2}, {0.3}},
			Y: [][]float64{{0.4, 0.5, 0.6}},
		},
	}

	if err := bp.Put(ctx, tok); err != nil {
		t.Fatalf("Put failed: %v", err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got := <-bp.Subscriber(i)
			if got.BatchID != 1 || len(got.TraceIDs) != 3 {
				t.Errorf("subscriber %d got unexpected token: %+v", i, got)
			}
		}(i)
	}
	wg.Wait()

	bp.Close()
}

func TestBroadcastPlaceCloseDrainsThenTerminates(t *testing.T) {
	ctx := context.Background()
	bp := NewBroadcastPlace[ForwardPayload]("test", 4, 2)
	go bp.Run(ctx)

	for i := 0; i < 3; i++ {
		err := bp.Put(ctx, Token[ForwardPayload]{BatchID: uint64(i + 1), TraceIDs: []uint64{uint64(i + 1)}})
		if err != nil {
			t.Fatalf("Put failed: %v", err)
		}
	}
	bp.Close()

	for sub := 0; sub < 2; sub++ {
		for expected := 0; expected < 3; expected++ {
			tok, ok := <-bp.Subscriber(sub)
			if !ok {
				t.Fatalf("subscriber %d: channel closed early at %d", sub, expected)
			}
			if tok.BatchID != uint64(expected+1) {
				t.Errorf("subscriber %d: expected BatchID %d, got %d", sub, expected+1, tok.BatchID)
			}
		}
		if _, ok := <-bp.Subscriber(sub); ok {
			t.Errorf("subscriber %d: channel still open after drain", sub)
		}
	}
}
