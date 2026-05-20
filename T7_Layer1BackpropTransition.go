package main

import (
	"fmt"
	"sync"
	"time"
)

// Layer1BackpropTransition updates one input->hidden edge using upstream dL/dh
// produced by layer-2 backprop. One worker per edge:
// - T7_00, T7_10 consume hidden 0 gradient
// - T7_01, T7_11 consume hidden 1 gradient
type Layer1BackpropTransition struct {
	featureIndex int
	hiddenIndex  int
	order        int
	gridSize     int
	learningRate float64
}

func NewLayer1BackpropTransition(featureIndex, hiddenIndex int, learningRate float64, gridSize, order int) *Layer1BackpropTransition {
	fmt.Printf("[T7_%d%d: Layer1 Backprop] Initialised (lr=%.6f).\n", featureIndex, hiddenIndex, learningRate)
	return &Layer1BackpropTransition{
		featureIndex: featureIndex,
		hiddenIndex:  hiddenIndex,
		order:        order,
		gridSize:     gridSize,
		learningRate: learningRate,
	}
}

// UpdateGridSize updates the gridSize used for weight basis calculation after grid extension.
// This ensures the transition generates weight updates with the correct number of basis functions.
func (t *Layer1BackpropTransition) UpdateGridSize(newGridSize int) {
	fmt.Printf("[T7_%d%d: Layer1 Backprop] GridSize updated: %d → %d\n", t.featureIndex, t.hiddenIndex, t.gridSize, newGridSize)
	t.gridSize = newGridSize
}

func (t *Layer1BackpropTransition) Run(
	pGradRequests chan<- GradientRequest,
	s10Requests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	gradInbox := make(chan *GradientToken)
	s10Inbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)
	pwAckInbox := make(chan bool)

	expectedID := uint64(1)
	for {
		// Read upstream gradient for this hidden node and TraceID.
		// P_Grad tracks read-count and deletes only after both layer-1 consumers read it.
		pGradRequests <- GradientRequest{
			TraceID:     expectedID,
			HiddenIndex: t.hiddenIndex,
			PeekOnly:    true,
			ReplyTo:     gradInbox,
		}
		gradToken := <-gradInbox
		if gradToken == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Read original input vector from S10 so we can evaluate B_i(x_feature).
		// All four layer-1 workers PeekOnly this same vault token.
		s10Requests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: s10Inbox}
		s10Token := <-s10Inbox
		if s10Token == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		x := s10Token.X[t.featureIndex]
		upstream := gradToken.UpstreamGrad
		numBasis := t.gridSize + t.order

		newWeights := make([]float64, numBasis)
		for i := 0; i < numBasis; i++ {
			basisVal := basisFunction(i, t.order, x, sw.Grid)

			// Layer-1 edge update uses upstream gradient instead of direct output error.
			newWeights[i] = sw.Weights[i] + 2*t.learningRate*upstream*basisVal
		}

		pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: pwAckInbox}
		<-pwAckInbox

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
