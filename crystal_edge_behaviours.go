package main

import "math"

// LinearEdgeBehaviour implements φ(x) = w₀ + w₁·x — a learnable affine
// function. Useful as a passthrough approximation and as the target for
// CrystalKAN symbolic crystallisation of near-linear spline edges.
type LinearEdgeBehaviour struct {
	pwInbox  chan *SplineWeights
	ackInbox chan bool
}

// NewLinearEdgeBehaviour does X.
func NewLinearEdgeBehaviour() *LinearEdgeBehaviour {
	return &LinearEdgeBehaviour{
		pwInbox:  make(chan *SplineWeights),
		ackInbox: make(chan bool),
	}
}

// ForwardLabel does X.
func (l *LinearEdgeBehaviour) ForwardLabel() string { return "linear" }

// Evaluate does X.
func (l *LinearEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: l.pwInbox}
	sw := <-l.pwInbox
	if len(sw.Weights) < 2 {
		return x, nil // identity fallback
	}
	return sw.Weights[0] + sw.Weights[1]*x, nil
}

// Update does X.
func (l *LinearEdgeBehaviour) Update(
	x float64, errVal float64,
	_ chan<- WeightReadRequest, _ chan<- WeightUpdateRequest,
) (float64, error) {
	// TODO: implement gradient update for linear weights
	return x * errVal, nil
}

// SinusoidalEdgeBehaviour implements φ(x) = a·sin(b·x + c) — a learnable
// sinusoidal function. Target for CrystalKAN crystallisation of periodic edges.
type SinusoidalEdgeBehaviour struct {
	pwInbox  chan *SplineWeights
	ackInbox chan bool
}

// NewSinusoidalEdgeBehaviour does X.
func NewSinusoidalEdgeBehaviour() *SinusoidalEdgeBehaviour {
	return &SinusoidalEdgeBehaviour{
		pwInbox:  make(chan *SplineWeights),
		ackInbox: make(chan bool),
	}
}

// ForwardLabel does X.
func (s *SinusoidalEdgeBehaviour) ForwardLabel() string { return "sin" }

// Evaluate does X.
func (s *SinusoidalEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
	sw := <-s.pwInbox
	if len(sw.Weights) < 3 {
		return math.Sin(x), nil // unit sin fallback
	}
	a, b, c := sw.Weights[0], sw.Weights[1], sw.Weights[2]
	return a * math.Sin(b*x+c), nil
}

// Update calculates the gradient update for sinusoidal parameters.
func (s *SinusoidalEdgeBehaviour) Update(
	x float64, errVal float64,
	_ chan<- WeightReadRequest, _ chan<- WeightUpdateRequest,
) (float64, error) {
	// TODO: implement gradient update for sinusoidal parameters
	return math.Sin(x) * errVal, nil
}

// PassThroughEdgeBehaviour implements φ(x) = x — the identity function.
// No learnable parameters. Used by CrystalKAN for vertical compression:
// an edge determined to be near-identity can be frozen as a passthrough,
// eliminating its P_W overhead entirely.
type PassThroughEdgeBehaviour struct{}

// NewPassThroughEdgeBehaviour does X.
func NewPassThroughEdgeBehaviour() *PassThroughEdgeBehaviour {
	return &PassThroughEdgeBehaviour{}
}

// ForwardLabel does X.
func (p *PassThroughEdgeBehaviour) ForwardLabel() string { return "passthrough" }

// Evaluate does X.
func (p *PassThroughEdgeBehaviour) Evaluate(x float64, _ chan<- WeightReadRequest) (float64, error) {
	return x, nil // no P_W read needed
}

// Update returns the gradient as is since identity has no parameters.
func (p *PassThroughEdgeBehaviour) Update(
	_ float64, errVal float64,
	_ chan<- WeightReadRequest, _ chan<- WeightUpdateRequest,
) (float64, error) {
	return errVal, nil // gradient passes through unchanged
}
