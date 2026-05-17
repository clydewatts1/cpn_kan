package main

import (
	"fmt"
	"sync"
	"time"
)

// BackpropTransition is the core of the backward pass.
// One T6 worker exists per input feature. For each training sample it:
//
//  1. Peeks P_Loss for the scalar error   (Y - prediction)
//  2. Peeks S10 for the original input X  (to re-evaluate the basis functions)
//  3. Reads current weights from P_W      (the weights that produced that phi(x))
//  4. Computes the gradient for every basis function:
//        dL/dw_i = -2 * error * B_i(x)
//  5. Applies gradient descent:
//        w_i_new = w_i - lr * dL/dw_i
//               = w_i + 2 * lr * error * B_i(x)
//  6. Writes the updated weights back to P_W
//
// Why re-evaluate the basis functions (step 2)?
// The fat token in S10 carries the original x value all the way through the
// network precisely so the backward pass never needs a separate memory lookup.
// This is the "stateless backpropagation" design choice described in ARCHITECTURE.md.
type BackpropTransition struct {
	featureID    int
	learningRate float64
	order        int
	gridSize     int
}

// NewBackpropTransition creates a T6 worker for the given feature.
// gridSize and order must match the P_W SplineWeightPlace for this feature.
func NewBackpropTransition(featureID int, learningRate float64, gridSize, order int) *BackpropTransition {
	fmt.Printf("[T6: Backprop %d] Initialised. Learning rate: %.4f\n", featureID, learningRate)
	return &BackpropTransition{
		featureID:    featureID,
		learningRate: learningRate,
		order:        order,
		gridSize:     gridSize,
	}
}

// Run is the goroutine entry point for T6.
func (b *BackpropTransition) Run(
	pLossRequests chan<- ErrorRequest,
	s10Requests   chan<- TokenRequest,
	pwReads       chan<- WeightReadRequest,
	pwUpdates     chan<- WeightUpdateRequest,
	totalExpected int,
	wg           *sync.WaitGroup,
) {
	defer wg.Done()

	// Each private inbox is unbuffered: we block until the Place responds.
	// This is intentional — it makes the two-phase protocol explicit.
	errorInbox := make(chan *ErrorToken)
	s10Inbox   := make(chan *Envelope)
	pwInbox    := make(chan *SplineWeights)
	pwAckInbox := make(chan bool)

	expectedID := uint64(1)
	fmt.Printf("[T6: Backprop %d] Worker started. Waiting for error tokens...\n", b.featureID)
	fmt.Printf("[T6: Backprop %d] -------------------------------------------------\n", b.featureID)

	for {
		// ── STEP 1: Wait for the error signal ────────────────────────────
		// P_Loss only has this token after T5 has completed the forward pass
		// for this TraceID. We poll until it appears.
		pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
		errToken := <-errorInbox
		if errToken == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// ── STEP 2: Retrieve the original input from S10 ─────────────────
		// We need x[featureID] to re-evaluate the basis functions at the
		// exact point that was used in the forward pass.
		s10Requests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: s10Inbox}
		s10Token := <-s10Inbox
		if s10Token == nil {
			// Shouldn't happen (T3 fills S10 before T4 runs), but be safe.
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// ── STEP 3: Read current weights from P_W ────────────────────────
		// These are the exact weights that produced the forward pass result.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		// ── STEP 4 & 5: Compute gradients and new weights ────────────────
		x := s10Token.X[b.featureID]
		errVal := errToken.Error
		numBasis := b.gridSize + b.order

		newWeights := make([]float64, numBasis)
		for i := 0; i < numBasis; i++ {
			// Evaluate the i-th basis function at the original input.
			// This is the same computation T4 used inside EvaluateSpline,
			// but here we need each B_i(x) separately for the per-weight gradient.
			basisVal := basisFunction(i, b.order, x, sw.Grid)

			// Loss = (TrueY - prediction)^2
			// dLoss/dprediction = -2 * errVal   (where errVal = TrueY - prediction)
			// dprediction/dw_i  = B_i(x)
			// dLoss/dw_i        = -2 * errVal * B_i(x)
			//
			// Gradient descent update:
			// w_i -= lr * dLoss/dw_i
			// w_i -= lr * (-2 * errVal * B_i(x))
			// w_i += 2 * lr * errVal * B_i(x)
			newWeights[i] = sw.Weights[i] + 2*b.learningRate*errVal*basisVal
		}

		// ── STEP 6: Write updated weights to P_W ─────────────────────────
		pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: pwAckInbox}
		<-pwAckInbox // block until P_W confirms the write

		// Show the change in phi(x) at this specific input point.
		// This is the most direct signal that the backward pass is working.
		oldPhi := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)
		newPhi := EvaluateSpline(x, newWeights, sw.Grid, sw.Order)

		fmt.Printf("[T6: Backprop %d] TraceID %d | x=%.4f | err=%.6f | phi: %.6f → %.6f\n",
			b.featureID, expectedID, x, errVal, oldPhi, newPhi)

		expectedID++
		if expectedID > uint64(totalExpected) {
			fmt.Printf("[T6: Backprop %d] -------------------------------------------------\n", b.featureID)
			fmt.Printf("[T6: Backprop %d] All %d tokens processed. Shutting down.\n",
				b.featureID, totalExpected)
			return
		}
	}
}
