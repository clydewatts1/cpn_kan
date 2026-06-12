package main

import "math"

// GradPayload carries the batch results computed by the backward pass.
type GradPayload struct {
	IsLut     bool
	AvgGrads  []float64
	BatchLoss float64
}

// Optimizer is the blueprint for any batch-based weight update strategy.
type Optimizer interface {
	Update(splines []float64, luts []int32, payload GradPayload)
	Reset(newNumBasis int)
}

// --- Adam Optimizer (Default) ---

// AdamOptimizer implements the Adam optimization algorithm.
type AdamOptimizer struct {
	LearningRate float64
	m            []float64
	v            []float64
	t            float64
	beta1        float64
	beta2        float64
	epsilon      float64
}

// NewAdamOptimizer creates a new AdamOptimizer.
func NewAdamOptimizer(numBasis int, lr float64) *AdamOptimizer {
	return &AdamOptimizer{
		LearningRate: lr,
		m:            make([]float64, numBasis),
		v:            make([]float64, numBasis),
		beta1:        0.9,
		beta2:        0.999,
		epsilon:      1e-8,
	}
}

// Update applies the Adam update step to the given splines and LUTs.
func (a *AdamOptimizer) Update(splines []float64, luts []int32, req GradPayload) {
	if req.IsLut {
		for i, g := range req.AvgGrads {
			delta := int32(math.Round(a.LearningRate * g))
			luts[i] += delta
		}
		return
	}

	a.t++
	for i, g := range req.AvgGrads {
		a.m[i] = a.beta1*a.m[i] + (1-a.beta1)*g
		a.v[i] = a.beta2*a.v[i] + (1-a.beta2)*(g*g)

		mHat := a.m[i] / (1 - math.Pow(a.beta1, a.t))
		vHat := a.v[i] / (1 - math.Pow(a.beta2, a.t))

		splines[i] += a.LearningRate * (mHat / (math.Sqrt(vHat) + a.epsilon))
	}
}

// Reset reinitializes the optimizer state for a new grid size.
func (a *AdamOptimizer) Reset(newNumBasis int) {
	a.m = make([]float64, newNumBasis)
	a.v = make([]float64, newNumBasis)
	a.t = 0.0
}

// --- Batch Kaczmarz Optimizer ---

// BatchKaczmarzOptimizer implements a batch-based Kaczmarz update strategy.
type BatchKaczmarzOptimizer struct {
	Relaxation float64
}

// NewBatchKaczmarzOptimizer creates a new BatchKaczmarzOptimizer.
func NewBatchKaczmarzOptimizer(relaxation float64) *BatchKaczmarzOptimizer {
	return &BatchKaczmarzOptimizer{Relaxation: relaxation}
}

// Update applies the Kaczmarz update step to the given splines and LUTs.
func (k *BatchKaczmarzOptimizer) Update(splines []float64, _ []int32, req GradPayload) {
	if req.IsLut {
		// Fallback for LUTs: You could define a default discrete step here,
		// or add a fallback discrete learning rate to the Kaczmarz struct.
		return
	}

	gradNormSq := 0.0
	for _, g := range req.AvgGrads {
		gradNormSq += g * g
	}

	if gradNormSq > 1e-12 {
		stepSize := (req.BatchLoss / gradNormSq) * k.Relaxation
		for i, g := range req.AvgGrads {
			splines[i] += stepSize * g
		}
	}
}

// Reset is a no-op for BatchKaczmarzOptimizer.
func (k *BatchKaczmarzOptimizer) Reset(_ int) {}
