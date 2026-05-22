package main

import "math"

// NewSplineWeights builds the knot grid and identity-initialised weights
// for one KAN edge. Called from main.go; the result is handed to
// P_W_SplineWeightPlace, which becomes the single source of truth.
//
// Identity init: each weight = Greville abscissa of its basis function,
// making phi(x) ≈ x at training start. Sanity check: input [0.1, 0.1]
// with Y=0.2 should give prediction ≈ 0.2 initially (x1 + x2).
func NewSplineWeights(gridSize, order int, minX, maxX float64) SplineWeights {
	numKnots := gridSize + 1 + 2*order
	grid := make([]float64, numKnots)
	step := (maxX - minX) / float64(gridSize)
	for i := range grid {
		grid[i] = minX + float64(i-order)*step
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

	return SplineWeights{Grid: grid, Weights: weights, Order: order, MinX: minX, MaxX: maxX}
}

// EvaluateSpline computes phi(x) = sum_i( weights[i] * B_{i,order}(x) ).
// Both forward transitions and result-export code call this helper so the
// spline math lives in exactly one place.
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
// Backprop workers call this directly because they need each B_i(x)
// separately to compute a per-weight gradient update.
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
