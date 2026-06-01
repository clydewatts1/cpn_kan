package main

import (
	"context"
	"sync"
)

// ForwardEdgeTransition is a stateless spline worker for any KAN edge
// in the forward pass. One instance handles exactly one edge and reads
// live weights from exactly one P_W place.
//
// Layer-1 usage:
// - srcRequests reads a shared feature token from S3.
// - dstIngress writes the activated value into one hidden-node fan-in place.
// - vaultIngress is nil because layer 1 does not need a hidden-value vault copy.
//
// Layer-2 usage:
//   - srcRequests reads a completed hidden activation token from P_H.
//   - dstIngress writes the activated value into P4 for the output sum.
//   - vaultIngress is non-nil so the raw hidden activation h is copied into
//     P_H_VaultPlace for the backward pass.
type ForwardEdgeTransition struct {
	fromIndex int
	toIndex   int
	label     string
}

// NewForwardEdgeTransition records which source index and destination index
// this edge connects. The struct is intentionally small because the mutable
// spline state stays in the P_W place instead of living inside the worker.
func NewForwardEdgeTransition(fromIndex, toIndex int, label string) *ForwardEdgeTransition {
	logf("[%s: Forward Edge] Initialised. from=%d to=%d\n", label, fromIndex, toIndex)

	return &ForwardEdgeTransition{fromIndex: fromIndex, toIndex: toIndex, label: label}
}

// Run processes one trace ID at a time.
//
// The controlling design choice in this refactor is that the source place,
// not the worker, handles waiting. S3 and P_H both queue requests when the
// requested token is not ready yet, so this worker can send one blocking
// consume request and wait for the reply without any polling loop.
func (t *ForwardEdgeTransition) Run(
	srcStream <-chan Token[ForwardPayload],
	srcRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	dstIngress chan<- Envelope,
	dstPlace *Place[ForwardPayload],
	vaultIngress chan<- Envelope,
	vaultBroadcast *BroadcastPlace[ForwardPayload],
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	srcInbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	for {
		var token *Envelope
		if srcStream != nil {
			streamTok, ok := <-srcStream
			if !ok {
				return
			}
			if len(streamTok.TraceIDs) == 0 || len(streamTok.Payload.X) == 0 || len(streamTok.Payload.Y) == 0 {
				continue
			}
			token = &Envelope{
				TraceID:        streamTok.TraceIDs[0],
				FeatureIndices: []int{t.fromIndex},
				X:              streamTok.Payload.X[0],
				Y:              []float64{streamTok.Payload.Y[0]},
			}
		} else {
			// Ask the source place to consume the next token for this TraceID.
			// The place itself queues the request until the token exists.
			srcRequests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: srcInbox}
			token = <-srcInbox
			if token == nil {
				return
			}
		}

		// Fetch the current weights from this edge's dedicated weight place.
		// The snapshot comes from P_W, so the worker stays stateless.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		x := token.X[0]
		phiVal := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)

		// Layer-2 edges also preserve the raw hidden activation h for backprop.
		// We intentionally copy the pre-activation value, not phi(h), because
		// the backward pass must re-evaluate the basis functions at h itself.
		// SESSION C.2a/C.2c: route vault write to BroadcastPlace when available;
		// fall through to legacy vaultIngress only when no broadcast path exists.
		// PHASE C.3: DELETE the else branch when legacy channels are removed.
		if vaultBroadcast != nil {
			_ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  token.TraceID,
				TraceIDs: []uint64{token.TraceID},
				Payload: ForwardPayload{
					X:              [][]float64{{x}},
					Y:              token.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		} else if vaultIngress != nil {
			vaultIngress <- Envelope{
				TraceID:        token.TraceID,
				FeatureIndices: []int{t.fromIndex},
				X:              []float64{x},
				Y:              token.Y,
			}
		}

		// Send the activated edge output into the next place in the net.
		// FeatureIndices carries the source identity so downstream fan-in places
		// can put each contribution into the correct slot.
		// SESSION C.2c: route to new p_h_in Place when available; fall through
		// to legacy dstIngress only when no new path exists (output-layer edges).
		// PHASE C.3: DELETE the else branch when legacy channels are removed.
		if dstPlace != nil {
			_ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  token.TraceID,
				TraceIDs: []uint64{token.TraceID},
				Payload: ForwardPayload{
					X:              [][]float64{{phiVal}},
					Y:              token.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		} else {
			dstIngress <- Envelope{
				TraceID:        token.TraceID,
				FeatureIndices: []int{t.fromIndex},
				X:              []float64{phiVal},
				Y:              token.Y,
			}
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
