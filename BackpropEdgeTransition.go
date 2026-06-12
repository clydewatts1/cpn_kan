package main

import (
	"context"
	"sync"
)

// BackpropEdgeTransition updates the B-spline weights for one KAN edge.
//
// The generic worker supports both backward layers by parameterising:
// - where the gradient signal comes from
// - where the basis-evaluation input comes from
// - whether an upstream gradient should be emitted after the local update
//
// Layer-2 usage:
// - pLossRequests is non-nil and provides the scalar prediction error.
// - pGradRequests is nil because there is no upstream hidden gradient source.
// - basisRequests reads the raw hidden activation h from P_H_VaultPlace.
// - gradIngress is non-nil so the worker emits dL/dh for layer 1.
// - inputIndex is 0 because each hidden-vault token carries one scalar h.
//
// Layer-1 usage:
// - pLossRequests is nil.
// - pGradRequests is non-nil and provides the upstream dL/dh from layer 2.
// - basisRequests reads the original input vector from S10.
// - gradIngress is nil because the chain terminates at the input layer.
// - inputIndex selects which original feature x_i to use from S10.
type BackpropEdgeTransition struct {
	inputIndex   int
	srcNodeIndex int
	dstNodeIndex int
	label        string
	learningRate float64
	order        int
	gridSize     int
}

// NewBackpropEdgeTransition captures the immutable routing metadata for one
// edge and the mutable training parameters that belong to the worker.
func NewBackpropEdgeTransition(
	inputIndex, srcNodeIndex, dstNodeIndex int,
	label string,
	learningRate float64,
	gridSize, order int,
) *BackpropEdgeTransition {
	logf("[%s: Backprop Edge] Initialised. inputIndex=%d srcNodeIndex=%d dstNodeIndex=%d lr=%.6f grid=%d order=%d\n",
		label, inputIndex, srcNodeIndex, dstNodeIndex, learningRate, gridSize, order)

	return &BackpropEdgeTransition{
		inputIndex:   inputIndex,
		srcNodeIndex: srcNodeIndex,
		dstNodeIndex: dstNodeIndex,
		label:        label,
		learningRate: learningRate,
		order:        order,
		gridSize:     gridSize,
	}
}

// UpdateGridSize keeps the worker's basis-count calculation aligned with the
// current P_W grid after an extension or reduction.
func (b *BackpropEdgeTransition) UpdateGridSize(newSize int) {
	logf("[%s: Backprop Edge] GridSize updated: %d -> %d\n", b.label, b.gridSize, newSize)
	b.gridSize = newSize
}

// Run executes one local gradient update per trace ID.
//
// Every read is intentionally blocking. The places already support pending
// request queues, so the worker does not need a poll/sleep loop. That keeps
// the control flow simple and removes the duplicated retry code that the
// refactor is targeting.
func (b *BackpropEdgeTransition) Run(
	pLossStream <-chan Token[ErrorPayload],
	pGradStream <-chan Token[GradientPayload],
	basisStream <-chan Token[ForwardPayload],
	pwReads chan<- WeightReadRequest,
	pGradDelta chan<- GradientDeltaRequest,
	gradPlace *Place[GradientPayload],
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	defer close(pGradDelta)

	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	for {
		// Read B error values from the loss/grad stream.
		var errVals []float64
		if pLossStream != nil {
			tok, ok := <-pLossStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Errors) == 0 {
				continue
			}
			errVals = make([]float64, len(tok.Payload.Errors))
			for sample := range tok.Payload.Errors {
				errVec := tok.Payload.Errors[sample]
				sumErr := 0.0
				for _, e := range errVec {
					sumErr += e
				}
				errVals[sample] = sumErr
			}
		} else {
			tok, ok := <-pGradStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
				continue
			}
			errVals = tok.Payload.Grads // [B]
		}

		B := len(errVals)

		// Read B basis values.
		basisTok, ok := <-basisStream
		if !ok {
			return
		}

		// One weight read for the entire batch.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		numBasis := b.gridSize + b.order
		rawGradsAccum := make([]float64, numBasis)
		weightedBasisSums := make([]float64, B)
		totalLoss := 0.0

		for sample := 0; sample < B; sample++ {
			x := basisTok.Payload.X[sample][b.inputIndex]
			errVal := errVals[sample]
			totalLoss += errVal * errVal
			weightedBasisSum := 0.0
			for i := 0; i < numBasis; i++ {
				bv := basisFunction(i, b.order, x, sw.Grid)
				weightedBasisSum += sw.Weights[i] * bv
				// Raw gradient dL/dw. DO NOT multiply by learningRate.
				rawGradsAccum[i] += 2 * errVal * bv
			}
			weightedBasisSums[sample] = errVal * weightedBasisSum
		}

		// Send ONE aggregated raw delta for the entire IO batch.
		pGradDelta <- GradientDeltaRequest{
			TraceID:    expectedID,
			RawGrads:   rawGradsAccum,
			SampleSize: B,
			SampleLoss: totalLoss,
			IsLut:      false,
		}

		// Emit upstream gradient if this is a layer-2 edge.
		if gradPlace != nil {
			_ = gradPlace.Put(context.Background(), Token[GradientPayload]{
				BatchID:  basisTok.BatchID,
				TraceIDs: basisTok.TraceIDs,
				Payload: GradientPayload{
					HiddenIndex: b.srcNodeIndex,
					Grads:       weightedBasisSums, // [B] upstream gradients
				},
			})
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
