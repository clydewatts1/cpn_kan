package main

import "math"

// LinearEdgeBehaviour implements φ(x) = w₀ + w₁·x — a learnable affine
// function. Useful as a passthrough approximation and as the target for
// CrystalKAN symbolic crystallisation of near-linear spline edges.
type LinearEdgeBehaviour struct {
	pwInbox  chan *SplineWeights
	ackInbox chan bool
}

func NewLinearEdgeBehaviour() *LinearEdgeBehaviour {
	return &LinearEdgeBehaviour{
		pwInbox:  make(chan *SplineWeights),
		ackInbox: make(chan bool),
	}
}

func (l *LinearEdgeBehaviour) ForwardLabel() string { return "linear" }

func (l *LinearEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: l.pwInbox}
	sw := <-l.pwInbox
	if len(sw.Weights) < 2 {
		return x, nil // identity fallback
	}
	return sw.Weights[0] + sw.Weights[1]*x, nil
}

func (l *LinearEdgeBehaviour) Update(
	x float64, errVal float64,
	pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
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

func NewSinusoidalEdgeBehaviour() *SinusoidalEdgeBehaviour {
	return &SinusoidalEdgeBehaviour{
		pwInbox:  make(chan *SplineWeights),
		ackInbox: make(chan bool),
	}
}

func (s *SinusoidalEdgeBehaviour) ForwardLabel() string { return "sin" }

func (s *SinusoidalEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
	sw := <-s.pwInbox
	if len(sw.Weights) < 3 {
		return math.Sin(x), nil // unit sin fallback
	}
	a, b, c := sw.Weights[0], sw.Weights[1], sw.Weights[2]
	return a * math.Sin(b*x+c), nil
}

func (s *SinusoidalEdgeBehaviour) Update(
	x float64, errVal float64,
	pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
	// TODO: implement gradient update for sinusoidal parameters
	return math.Sin(x) * errVal, nil
}

// PassThroughEdgeBehaviour implements φ(x) = x — the identity function.
// No learnable parameters. Used by CrystalKAN for vertical compression:
// an edge determined to be near-identity can be frozen as a passthrough,
// eliminating its P_W overhead entirely.
type PassThroughEdgeBehaviour struct{}

func NewPassThroughEdgeBehaviour() *PassThroughEdgeBehaviour {
	return &PassThroughEdgeBehaviour{}
}

func (p *PassThroughEdgeBehaviour) ForwardLabel() string { return "passthrough" }

func (p *PassThroughEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	return x, nil // no P_W read needed
}

func (p *PassThroughEdgeBehaviour) Update(
	x float64, errVal float64,
	pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
	return errVal, nil // gradient passes through unchanged
}
