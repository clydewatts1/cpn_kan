package main

import (
	"math"
	"math/rand"
)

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

// NewSplineWeightsWithStrategy builds the knot grid and initialises the B-spline
// weights according to the requested strategy. It always returns a valid SplineWeights
// struct, so the weight place and all downstream consumers remain unchanged.
//
// The rng parameter is a seeded random number generator. Pass nil to use the
// default identity strategy (identical to calling NewSplineWeights directly).
//
// Educational Comment for Beginner Go Programmers:
// A *rand.Rand is a pointer to a random number generator. By passing it as an argument,
// every edge shares the same seeded generator, ensuring a reproducible initialisation
// sequence across the whole network when a seed is set. If nil is passed, we fall through
// to the identity strategy which needs no randomness.
func NewSplineWeightsWithStrategy(gridSize, order int, minX, maxX float64, strategy string, rng *rand.Rand) SplineWeights {
	// Always build the identity base first — the knot grid is shared by all strategies.
	sw := NewSplineWeights(gridSize, order, minX, maxX)
	domainSpan := maxX - minX

	switch strategy {

	// "zero": set every weight to zero. The network starts as a flat, zero function.
	// This is a fully symmetric start that relies entirely on the gradient to differentiate edges.
	case "zero":
		for i := range sw.Weights {
			sw.Weights[i] = 0.0
		}

	// "random_uniform": draw each weight uniformly from the domain [minX, maxX].
	// This gives a high-variance, non-linear starting shape on every edge.
	// Good for targets that are far from linear from the very start.
	case "random_uniform":
		for i := range sw.Weights {
			// rng.Float64() returns a value in [0, 1). We scale it to [minX, maxX].
			sw.Weights[i] = minX + rng.Float64()*domainSpan
		}

	// "random_normal": draw each weight from a Gaussian centred at 0 with sigma = span/4.
	// Most weights will lie within one standard deviation of 0, producing a moderate spread
	// that is softer than random_uniform. Inspired by Xavier initialisation in deep learning.
	case "random_normal":
		sigma := domainSpan / 4.0
		for i := range sw.Weights {
			// rng.NormFloat64() returns a sample from the standard normal N(0,1).
			// We scale by sigma to match the target distribution N(0, sigma).
			sw.Weights[i] = rng.NormFloat64() * sigma
		}

	// "small_noise": add a small perturbation (5% of domain span) to each identity weight.
	// This preserves the warm-start property of the identity strategy (phi(x) ≈ x) while
	// breaking the exact symmetry that can trap identical edges in identical gradient paths.
	// This is the recommended strategy for most non-trivial training runs.
	case "small_noise":
		noiseScale := 0.05 * domainSpan
		for i := range sw.Weights {
			// rng.NormFloat64() gives zero-mean noise; we scale it to 5% of the domain span.
			sw.Weights[i] += rng.NormFloat64() * noiseScale
		}

	// "greville_x2": approximate phi(x) = x^2
	// We evaluate the target function at the Greville abscissae (which happen to be
	// the identity weights computed by NewSplineWeights).
	case "greville_x2":
		for i := range sw.Weights {
			tau_i := sw.Weights[i]
			sw.Weights[i] = tau_i * tau_i
		}

	// "greville_sin": approximate phi(x) = sin(x)
	case "greville_sin":
		for i := range sw.Weights {
			tau_i := sw.Weights[i]
			sw.Weights[i] = math.Sin(tau_i)
		}

	// "greville_log": approximate phi(x) = log(x)
	// We clamp the domain to a small positive epsilon (1e-8) to avoid math.NaN
	// or math.Inf on domains that cross or touch zero.
	case "greville_log":
		for i := range sw.Weights {
			tau_i := sw.Weights[i]
			if tau_i < 1e-8 {
				tau_i = 1e-8
			}
			sw.Weights[i] = math.Log(tau_i)
		}

	// "identity" (default): keep the Greville weights produced by NewSplineWeights.
	// No modification is needed — sw is already initialised to the identity mapping.
	default:
		// identity — nothing to change
	}

	return sw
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

// GramSchmidtOrthogonalize takes a slice of weight vectors (one per sibling edge
// feeding the same output node) and returns new weight vectors that are mutually
// orthogonal. It uses the classical Gram-Schmidt process.
// To preserve the scale of the original initialisation, each orthogonalised vector
// is scaled to have the same L2 norm as the original vectors (approximated by the
// first vector's norm, assuming they all started with similar scale).
func GramSchmidtOrthogonalize(vecs [][]float64) [][]float64 {
	if len(vecs) == 0 {
		return vecs
	}
	
	dim := len(vecs[0])
	out := make([][]float64, len(vecs))
	
	// Helper to compute dot product
	dot := func(u, v []float64) float64 {
		sum := 0.0
		for i := 0; i < dim; i++ {
			sum += u[i] * v[i]
		}
		return sum
	}
	
	// Compute reference norm from the first vector
	refNormSq := dot(vecs[0], vecs[0])
	refNorm := math.Sqrt(refNormSq)
	if refNorm < 1e-12 {
		refNorm = 1.0 // Fallback if vector is zero
	}

	for i := 0; i < len(vecs); i++ {
		// v_i = u_i
		out[i] = make([]float64, dim)
		copy(out[i], vecs[i])
		
		// v_i = v_i - sum_{j<i} proj_{v_j}(u_i)
		for j := 0; j < i; j++ {
			vjNormSq := dot(out[j], out[j])
			if vjNormSq > 1e-12 {
				projScale := dot(vecs[i], out[j]) / vjNormSq
				for k := 0; k < dim; k++ {
					out[i][k] -= projScale * out[j][k]
				}
			}
		}
		
		// Rescale to match reference norm
		viNorm := math.Sqrt(dot(out[i], out[i]))
		if viNorm > 1e-12 {
			scale := refNorm / viNorm
			for k := 0; k < dim; k++ {
				out[i][k] *= scale
			}
		}
	}
	
	return out
}
