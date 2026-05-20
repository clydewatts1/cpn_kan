package main

import (
	"fmt"
	"sync"
	"time"
)

// Layer1Transition runs one spline edge from input feature -> hidden node.
// Example edge labels in this project:
// - T4_00: x0 -> h0
// - T4_01: x0 -> h1
// - T4_10: x1 -> h0
// - T4_11: x1 -> h1
//
// The worker is stateless: it reads the current weights from its P_W place for each token.
type Layer1Transition struct {
	featureIndex int
	hiddenIndex  int
	order        int
	gridSize     int
}

func NewLayer1Transition(featureIndex, hiddenIndex, gridSize, order int) *Layer1Transition {
	fmt.Printf("[T4_%d%d: Layer1] Initialised (grid=%d, order=%d).\n", featureIndex, hiddenIndex, gridSize, order)
	return &Layer1Transition{
		featureIndex: featureIndex,
		hiddenIndex:  hiddenIndex,
		order:        order,
		gridSize:     gridSize,
	}
}

// UpdateGridSize updates the gridSize used for weight basis calculation after grid extension.
// This ensures the transition generates weight updates with the correct number of basis functions.
func (t *Layer1Transition) UpdateGridSize(newGridSize int) {
	fmt.Printf("[T4_%d%d: Layer1] GridSize updated: %d → %d\n", t.featureIndex, t.hiddenIndex, t.gridSize, newGridSize)
	t.gridSize = newGridSize
}

func (t *Layer1Transition) Run(
	s3Requests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	phIngress chan<- Envelope,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	s3Inbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	for {
		// Phase 1: peek token from the feature vault.
		s3Requests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: s3Inbox}
		if peek := <-s3Inbox; peek == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Phase 2: consume token so this edge owns this TraceID's work item.
		s3Requests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: s3Inbox}
		token := <-s3Inbox
		if token == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Pull live weights from the dedicated edge weight place.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		x := token.X[0]
		phiVal := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)

		// FeatureIndices carries source feature identity so P_H can fan-in correctly.
		phIngress <- Envelope{
			TraceID:        token.TraceID,
			FeatureIndices: []int{t.featureIndex},
			X:              []float64{phiVal},
			Y:              token.Y,
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
