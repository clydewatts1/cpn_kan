package main

// SplineEdgeBehaviour implements EdgeBehaviour for B-spline parameterised edges.
// This wraps the spline evaluation and update logic that was previously
// embedded directly in ForwardEdgeTransition and BackpropEdgeTransition.
type SplineEdgeBehaviour struct {
	order    int
	gridSize int
	pwInbox  chan *SplineWeights
	ackInbox chan bool
}

// NewSplineEdgeBehaviour does X.
func NewSplineEdgeBehaviour(order, gridSize int) *SplineEdgeBehaviour {
	return &SplineEdgeBehaviour{
		order:    order,
		gridSize: gridSize,
		pwInbox:  make(chan *SplineWeights),
		ackInbox: make(chan bool),
	}
}

// ForwardLabel does X.
func (s *SplineEdgeBehaviour) ForwardLabel() string { return "spline" }

// Evaluate does X.
func (s *SplineEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
	sw := <-s.pwInbox
	return EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order), nil
}

// Update does X.
func (s *SplineEdgeBehaviour) Update(
	x float64,
	errVal float64,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
	sw := <-s.pwInbox

	numBasis := s.gridSize + s.order
	newWeights := make([]float64, numBasis)
	weightedBasisSum := 0.0
	for i := 0; i < numBasis; i++ {
		bv := basisFunction(i, s.order, x, sw.Grid)
		weightedBasisSum += sw.Weights[i] * bv
		newWeights[i] = sw.Weights[i] + 2*errVal*bv
	}
	pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: s.ackInbox}
	<-s.ackInbox
	return weightedBasisSum, nil
}
