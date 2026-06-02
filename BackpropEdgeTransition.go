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
	pLossRequests chan<- ErrorRequest,
	pGradStream <-chan Token[GradientPayload],
	pGradRequests chan<- GradientRequest,
	basisStream <-chan Token[ForwardPayload],
	basisRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
	gradPlace *Place[GradientPayload],
	gradIngress chan<- GradientToken,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	errorInbox := make(chan *ErrorToken)
	gradInbox := make(chan *GradientToken)
	basisInbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)
	ackInbox := make(chan bool)

	expectedID := uint64(1)
	for {
		// Step 1: obtain the gradient signal for this sample.
		// Layer 2 uses the scalar prediction error from P_Loss.
		// Layer 1 uses the upstream hidden gradient from P_Grad.
		var errVal float64
		if pLossRequests != nil {
			pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
			errToken := <-errorInbox
			if errToken == nil {
				return
			}
			errVal = errToken.Error
		} else if pGradStream != nil {
			// SESSION D: read gradient from new BroadcastPlace subscriber stream.
			// PHASE E: DELETE the pGradRequests else-branch when P_Loss is also migrated.
			tok, ok := <-pGradStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
				continue
			}
			errVal = tok.Payload.Grads[0]
		} else {
			pGradRequests <- GradientRequest{
				TraceID:     expectedID,
				HiddenIndex: b.dstNodeIndex,
				PeekOnly:    true,
				ReplyTo:     gradInbox,
			}
			gradToken := <-gradInbox
			if gradToken == nil {
				return
			}
			errVal = gradToken.UpstreamGrad
		}

		// Step 2: read the value at which the basis functions must be re-evaluated.
		// For layer 1 this comes from a dedicated S10 broadcast subscriber.
		// For deeper layers we keep the existing request path from hidden vault places.
		var basisToken *Envelope
		if basisStream != nil {
			tok, ok := <-basisStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.X) == 0 || len(tok.Payload.Y) == 0 {
				continue
			}
			basisToken = &Envelope{
				TraceID: tok.TraceIDs[0],
				X:       tok.Payload.X[0],
				Y:       []float64{tok.Payload.Y[0]},
			}
		} else {
			basisRequests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: basisInbox}
			basisToken = <-basisInbox
			if basisToken == nil {
				return
			}
		}

		// Step 3: read the current spline weights for this edge.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		x := basisToken.X[b.inputIndex]
		numBasis := b.gridSize + b.order
		newWeights := make([]float64, numBasis)
		weightedBasisSum := 0.0

		// Step 4: compute each local basis value, accumulate the upstream chain
		// term, and produce the next weight vector using the same gradient rule
		// as the existing edge-specific implementations.
		for i := 0; i < numBasis; i++ {
			bv := basisFunction(i, b.order, x, sw.Grid)
			weightedBasisSum += sw.Weights[i] * bv
			newWeights[i] = sw.Weights[i] + 2*b.learningRate*errVal*bv
		}

		// Step 5: commit the weight update back into the edge's P_W place.
		pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: ackInbox}
		<-ackInbox

		// Step 6: layer-2 edges emit dL/dh so the layer-1 workers can continue
		// the chain rule. Layer-1 edges pass nil here, so the backward chain ends.
		// SESSION D: Route gradient write to new p_grad_in Place when available;
		// fall through to legacy gradIngress only when no new path exists.
		// PHASE E: DELETE the else branch when legacy channels are removed.
		if gradPlace != nil {
			_ = gradPlace.Put(context.Background(), Token[GradientPayload]{
				BatchID:  1, // tok is not in scope, hardcoding B=1 BatchID
				TraceIDs: []uint64{expectedID},
				Payload: GradientPayload{
					HiddenIndex: b.srcNodeIndex,
					Grads:       []float64{errVal * weightedBasisSum},
				},
			})
		} else if gradIngress != nil {
			gradIngress <- GradientToken{
				TraceID:      expectedID,
				HiddenIndex:  b.srcNodeIndex,
				UpstreamGrad: errVal * weightedBasisSum,
			}
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
