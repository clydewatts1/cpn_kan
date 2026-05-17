package main

import (
	"fmt"
	"math"
	"sync"
	"time"
)

// ---------------------------------------------------------
// SPLINE MATH HELPERS
// Package-level so both T4 (forward) and T6 (backward) can call them.
// ---------------------------------------------------------

// NewSplineWeights builds the knot grid and identity-initialised weights
// for one KAN edge. Called from main.go; the result is handed to
// P_W_SplineWeightPlace, which becomes the single source of truth.
//
// Identity init: each weight = Greville abscissa of its basis function,
// making phi(x) ≈ x at training start. Sanity check: input [0.1, 0.1]
// with Y=0.2 should give prediction ≈ 0.2 initially (x1 + x2).
func NewSplineWeights(gridSize, order int) SplineWeights {
	numKnots := gridSize + 1 + 2*order
	grid := make([]float64, numKnots)
	step := 1.0 / float64(gridSize)
	for i := range grid {
		grid[i] = float64(i-order) * step
	}

	numBasis := gridSize + order
	weights := make([]float64, numBasis)
	for i := 0; i < numBasis; i++ {
		sum := 0.0
		for j := 1; j <= order; j++ {
			sum += grid[i+j]
		}
		weights[i] = sum / float64(order)
	}

	return SplineWeights{Grid: grid, Weights: weights, Order: order}
}

// EvaluateSpline computes phi(x) = sum_i( weights[i] * B_{i,order}(x) ).
// Used by T4 (forward pass) and by T6 (before/after verification).
func EvaluateSpline(x float64, weights, grid []float64, order int) float64 {
	result := 0.0
	for i := range weights {
		result += weights[i] * basisFunction(i, order, x, grid)
	}
	return result
}

// basisFunction evaluates B_{i,k}(x) via Cox-de Boor recursion.
//
// Base case (k=1): step function, 1 inside [knot_i, knot_{i+1}), else 0.
// Recursive case: blended combination of two lower-order bases.
//
// Called by EvaluateSpline (T4) and directly by T6 for per-basis gradients:
// dL/dw_i = -2 * error * B_i(x)
func basisFunction(i, order int, x float64, grid []float64) float64 {
	if order == 1 {
		if grid[i] <= x && x < grid[i+1] {
			return 1.0
		}
		if x == grid[len(grid)-1] && i == len(grid)-2 {
			return 1.0
		}
		return 0.0
	}

	result := 0.0

	leftDenom := grid[i+order-1] - grid[i]
	if math.Abs(leftDenom) > 1e-10 {
		result += ((x - grid[i]) / leftDenom) * basisFunction(i, order-1, x, grid)
	}

	rightDenom := grid[i+order] - grid[i+1]
	if math.Abs(rightDenom) > 1e-10 {
		result += ((grid[i+order] - x) / rightDenom) * basisFunction(i+1, order-1, x, grid)
	}

	return result
}

// ---------------------------------------------------------
// T4 BSPLINE TRANSITION (stateless — weights live in P_W)
// ---------------------------------------------------------

// BSplineTransition no longer owns its weights. It knows its featureID,
// order, and gridSize for logging, but fetches live weights from P_W on
// every token. This makes T4 a pure stateless worker in the CPN sense.
type BSplineTransition struct {
	featureID int
	order     int
	gridSize  int
}

// NewBSplineTransition creates a T4 descriptor.
// Call NewSplineWeights() separately to create initial weights for P_W.
func NewBSplineTransition(featureID, gridSize, order int) *BSplineTransition {
	fmt.Printf("[T4: BSpline %d] Initialised. Grid: %d intervals, Order: %d, Basis functions: %d\n",
		featureID, gridSize, order, gridSize+order)
	return &BSplineTransition{featureID: featureID, order: order, gridSize: gridSize}
}

// Run is the goroutine entry point for T4.
// For each micro-token from S3:
//  1. Peek S3 — confirm the token exists
//  2. Consume it
//  3. Fetch current weights from P_W  (Phase 2: no longer internal state)
//  4. Evaluate phi(x) with those weights
//  5. Push the activated envelope to P4
func (b *BSplineTransition) Run(
	s3Requests   chan<- TokenRequest,
	pwReads      chan<- WeightReadRequest,
	p4Ingress    chan<- Envelope,
	totalExpected int,
	wg           *sync.WaitGroup,
) {
	defer wg.Done()

	s3Inbox := make(chan *Envelope)
	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	fmt.Printf("[T4: BSpline %d] Worker started. Waiting for TraceID 1...\n", b.featureID)

	for {
		// Phase 1: peek S3
		s3Requests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: s3Inbox}
		if peek := <-s3Inbox; peek == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Phase 2: consume S3
		s3Requests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: s3Inbox}
		token := <-s3Inbox
		if token == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Read live weights from P_W.
		// After T6 updates P_W, the next sample automatically uses the improved weights.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		inputX := token.X[0]
		activatedValue := EvaluateSpline(inputX, sw.Weights, sw.Grid, sw.Order)

		fmt.Printf("[T4: BSpline %d] TraceID %d | phi(%.4f) = %.6f\n",
			b.featureID, expectedID, inputX, activatedValue)

		p4Ingress <- Envelope{
			TraceID:        token.TraceID,
			FeatureIndices: token.FeatureIndices,
			X:              []float64{activatedValue},
			Y:              token.Y,
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			fmt.Printf("[T4: BSpline %d] All %d tokens processed. Shutting down.\n",
				b.featureID, totalExpected)
			return
		}
	}
}
