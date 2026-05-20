package main

import (
	"fmt"
	"sync"
	"time"
)

// Layer2BackpropTransition updates one hidden->output edge and emits upstream dL/dh.
// One worker per hidden node output edge:
// - T7_20 updates weights on h0->out and emits gradient for hidden 0
// - T7_21 updates weights on h1->out and emits gradient for hidden 1
type Layer2BackpropTransition struct {
	hiddenIndex  int
	order        int
	gridSize     int
	learningRate float64
}

func NewLayer2BackpropTransition(hiddenIndex int, learningRate float64, gridSize, order int) *Layer2BackpropTransition {
	fmt.Printf("[T7_2%d: Layer2 Backprop] Initialised (lr=%.6f).\n", hiddenIndex, learningRate)
	return &Layer2BackpropTransition{
		hiddenIndex:  hiddenIndex,
		order:        order,
		gridSize:     gridSize,
		learningRate: learningRate,
	}
}

// UpdateGridSize updates the gridSize used for weight basis calculation after grid extension.
// This ensures the transition generates weight updates with the correct number of basis functions.
func (t *Layer2BackpropTransition) UpdateGridSize(newGridSize int) {
	fmt.Printf("[T7_2%d: Layer2 Backprop] GridSize updated: %d → %d\n", t.hiddenIndex, t.gridSize, newGridSize)
	t.gridSize = newGridSize
}

func (t *Layer2BackpropTransition) Run(
	pLossRequests chan<- ErrorRequest,
	phVaultRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
	pGradIngress chan<- GradientToken,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	errorInbox := make(chan *ErrorToken)
	hiddenInbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)
	pwAckInbox := make(chan bool)

	expectedID := uint64(1)
	for {
		// Read global prediction error for this sample. We peek so both layer-2 workers can read.
		pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
		errToken := <-errorInbox
		if errToken == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Read hidden activation h for this specific hidden node.
		phVaultRequests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: hiddenInbox}
		hiddenToken := <-hiddenInbox
		if hiddenToken == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		h := hiddenToken.X[0]
		errVal := errToken.Error
		numBasis := t.gridSize + t.order

		newWeights := make([]float64, numBasis)
		weightedBasisSum := 0.0

		for i := 0; i < numBasis; i++ {
			basisVal := basisFunction(i, t.order, h, sw.Grid)

			// Save weighted basis sum for chain-rule upstream gradient to layer 1.
			weightedBasisSum += sw.Weights[i] * basisVal

			// Same per-basis update rule already used in existing T6:
			// w_i <- w_i + 2 * lr * error * B_i(input)
			newWeights[i] = sw.Weights[i] + 2*t.learningRate*errVal*basisVal
		}

		pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: pwAckInbox}
		<-pwAckInbox

		upstream := errVal * weightedBasisSum
		pGradIngress <- GradientToken{
			TraceID:      expectedID,
			HiddenIndex:  t.hiddenIndex,
			UpstreamGrad: upstream,
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
