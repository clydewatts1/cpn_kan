package main

import (
	"fmt"
	"sync"
	"time"
)

// Layer2Transition runs one spline edge from hidden node -> output aggregator.
// Example edge labels in this project:
// - T5_00: h0 -> out
// - T5_10: h1 -> out
//
// IMPORTANT:
// Each consumed hidden token must be sent to BOTH destinations:
// 1) hidden vault (for layer-2 backprop's B_i(h) computation)
// 2) output aggregator P4 (for forward prediction sum)
// Missing either send can deadlock the cycle.
type Layer2Transition struct {
	hiddenIndex int
	order       int
	gridSize    int
}

func NewLayer2Transition(hiddenIndex, gridSize, order int) *Layer2Transition {
	fmt.Printf("[T5_%d0: Layer2] Initialised (grid=%d, order=%d).\n", hiddenIndex, gridSize, order)
	return &Layer2Transition{
		hiddenIndex: hiddenIndex,
		order:       order,
		gridSize:    gridSize,
	}
}

// UpdateGridSize updates the gridSize used for weight basis calculation after grid extension.
// This ensures the transition generates weight updates with the correct number of basis functions.
func (t *Layer2Transition) UpdateGridSize(newGridSize int) {
	fmt.Printf("[T5_%d0: Layer2] GridSize updated: %d → %d\n", t.hiddenIndex, t.gridSize, newGridSize)
	t.gridSize = newGridSize
}

func (t *Layer2Transition) Run(
	phRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	p4Ingress chan<- Envelope,
	phVaultIngress chan<- Envelope,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	phInbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	for {
		// Phase 1: peek the assembled hidden activation token.
		phRequests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: phInbox}
		if peek := <-phInbox; peek == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Phase 2: consume hidden token from P_H.
		phRequests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: phInbox}
		hiddenToken := <-phInbox
		if hiddenToken == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Send #1: forward the raw hidden activation to the hidden vault for T7 layer-2.
		// This is a separate send from the P4 send below.
		phVaultIngress <- Envelope{
			TraceID:        hiddenToken.TraceID,
			FeatureIndices: []int{t.hiddenIndex},
			X:              []float64{hiddenToken.X[0]},
			Y:              hiddenToken.Y,
		}

		// Evaluate this edge's spline phi(h).
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox
		h := hiddenToken.X[0]
		phiVal := EvaluateSpline(h, sw.Weights, sw.Grid, sw.Order)

		// Send #2: push phi(h) to output fan-in place P4.
		p4Ingress <- Envelope{
			TraceID:        hiddenToken.TraceID,
			FeatureIndices: []int{t.hiddenIndex},
			X:              []float64{phiVal},
			Y:              hiddenToken.Y,
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
