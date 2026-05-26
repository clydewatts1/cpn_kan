package main

import "sync"

type LutForwardEdgeTransition struct {
	fromIndex int
	toIndex   int
	label     string
}

func NewLutForwardEdgeTransition(fromIndex, toIndex int, label string) *LutForwardEdgeTransition {
	logf("[%s: LUT Forward Edge] Initialised. from=%d to=%d\n", label, fromIndex, toIndex)
	return &LutForwardEdgeTransition{fromIndex: fromIndex, toIndex: toIndex, label: label}
}

func (t *LutForwardEdgeTransition) Run(
	srcRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	dstIngress chan<- Envelope,
	vaultIngress chan<- Envelope,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	srcInbox := make(chan *Envelope)
	pwInbox := make(chan *LutWeights) // Expects LUTs instead of Splines

	expectedID := uint64(1)
	for {
		srcRequests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: srcInbox}
		token := <-srcInbox
		if token == nil { return }

		// Request the LUT snapshot
		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox

		x := token.X[0]
		idx := GetLutIndex(x, lw.MinX, lw.MaxX, lw.NumBins)
		phiVal := lw.LUT[idx]

		if vaultIngress != nil {
			vaultIngress <- Envelope{
				TraceID:        token.TraceID,
				FeatureIndices: []int{t.fromIndex},
				X:              []float64{x},
				Y:              token.Y,
			}
		}

		dstIngress <- Envelope{
			TraceID:        token.TraceID,
			FeatureIndices: []int{t.fromIndex},
			X:              []float64{phiVal},
			Y:              token.Y,
		}

		expectedID++
		if expectedID > uint64(totalExpected) { return }
	}
}
