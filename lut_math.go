package main

import (
	"math"
	"math/rand"
)

// LutWeights holds the discretized bins for a single edge using integer quantization.
// In Go, struct fields start with an uppercase letter to make them exported (public)
// to other files in the same package (main).
type LutWeights struct {
	NumBins    int32
	MinX       int32 // Scaled integer boundary
	MaxX       int32 // Scaled integer boundary
	ScaleShift uint8 // Bit-shift factor for decimal precision (e.g., 12 bits = 4096 multiplier)
	LUT        []int32
}

// NewLutWeights initializes a linear mapping (phi(x) = x) as a warm start, using integer quantization.
// We pass a float64 minX and maxX, then scale them up to int32 using scaleShift.
//
// Educational Comment for Beginner Go Programmers:
// Go does not implicitly convert numeric types. To do arithmetic between float64 and integer,
// you must write explicit type conversions (e.g. float64(1 << scaleShift)).
// Pointers (e.g. *LutWeights) are used to return the address of the newly allocated struct,
// preventing copying large structs across stack frames.
func NewLutWeights(numBins int, minX, maxX float64, scaleShift uint8) *LutWeights {
	// 1 << scaleShift is equivalent to 2^scaleShift. Using a bitwise left shift (<<)
	// is a highly efficient way to compute powers of 2.
	multiplier := float64(int(1 << scaleShift))
	
	minXInt := int32(math.Round(minX * multiplier))
	maxXInt := int32(math.Round(maxX * multiplier))
	
	lut := make([]int32, numBins)
	for i := 0; i < numBins; i++ {
		progress := float64(i) / float64(numBins-1)
		valFloat := minX + progress*(maxX-minX)
		lut[i] = int32(math.Round(valFloat * multiplier))
	}
	
	return &LutWeights{
		NumBins:    int32(numBins),
		MinX:       minXInt,
		MaxX:       maxXInt,
		ScaleShift: scaleShift,
		LUT:        lut,
	}
}

// NewLutWeightsWithStrategy builds a LUT and fills it according to the requested
// initialisation strategy. It mirrors NewSplineWeightsWithStrategy so that the
// same strategy keyword works seamlessly for both engine modes.
//
// Educational Comment for Beginner Go Programmers:
// Integer arithmetic is much faster than floating-point on most hardware, which is
// why LUT values are stored as int32 scaled by 2^scaleShift. All random values
// generated in float64 space must be quantised to int32 before storing in the LUT.
func NewLutWeightsWithStrategy(numBins int, minX, maxX float64, scaleShift uint8, strategy string, rng *rand.Rand) *LutWeights {
	// Always build the identity LUT first — all strategies start from a valid struct.
	lw := NewLutWeights(numBins, minX, maxX, scaleShift)
	multiplier := float64(int(1 << scaleShift))
	domainSpan := maxX - minX

	switch strategy {

	// "zero": every bin is set to the quantised representation of 0.0.
	// The network will output zero for any input — a maximally symmetric start.
	case "zero":
		for i := range lw.LUT {
			lw.LUT[i] = 0
		}

	// "random_uniform": fill each bin with a value drawn uniformly from [minX, maxX],
	// then quantise it to the int32 scale. Produces a jagged, high-variance starting shape.
	case "random_uniform":
		for i := range lw.LUT {
			valFloat := minX + rng.Float64()*domainSpan
			lw.LUT[i] = int32(math.Round(valFloat * multiplier))
		}

	// "random_normal": draw from N(0, sigma) where sigma = domain_span / 4,
	// then clamp to [minX, maxX] and quantise. Softer than random_uniform.
	case "random_normal":
		sigma := domainSpan / 4.0
		for i := range lw.LUT {
			valFloat := rng.NormFloat64() * sigma
			// Clamp to the valid LUT domain to avoid out-of-range quantisation artifacts.
			if valFloat < minX {
				valFloat = minX
			}
			if valFloat > maxX {
				valFloat = maxX
			}
			lw.LUT[i] = int32(math.Round(valFloat * multiplier))
		}

	// "small_noise": add a small perturbation (5% of domain span) to each linear-ramp value.
	// The quantised noise is added directly to the already-quantised identity bin.
	case "small_noise":
		noiseScaleInt := int32(math.Round(0.05 * domainSpan * multiplier))
		for i := range lw.LUT {
			// We sample noise as a fraction of noiseScaleInt so the perturbation is bounded.
			noise := int32(math.Round(rng.NormFloat64() * float64(noiseScaleInt)))
			lw.LUT[i] += noise
		}

	// "greville_x2": approximate phi(x) = x^2
	// For LUT, the "Greville abscissa" is the midpoint x-value of each bin.
	case "greville_x2":
		for i := 0; i < numBins; i++ {
			progress := (float64(i) + 0.5) / float64(numBins)
			x_i := minX + progress*domainSpan
			lw.LUT[i] = int32(math.Round(x_i * x_i * multiplier))
		}

	// "greville_sin": approximate phi(x) = sin(x)
	case "greville_sin":
		for i := 0; i < numBins; i++ {
			progress := (float64(i) + 0.5) / float64(numBins)
			x_i := minX + progress*domainSpan
			lw.LUT[i] = int32(math.Round(math.Sin(x_i) * multiplier))
		}

	// "greville_log": approximate phi(x) = log(x)
	// We clamp the domain to a small positive epsilon (1e-8) to avoid math.NaN
	// or math.Inf on domains that cross or touch zero.
	case "greville_log":
		for i := 0; i < numBins; i++ {
			progress := (float64(i) + 0.5) / float64(numBins)
			x_i := minX + progress*domainSpan
			if x_i < 1e-8 {
				x_i = 1e-8
			}
			lw.LUT[i] = int32(math.Round(math.Log(x_i) * multiplier))
		}

	// "identity" (default): keep the linear ramp produced by NewLutWeights.
	default:
		// identity — nothing to change
	}

	return lw
}

// GetLutIndex maps a scaled continuous input feature to an integer memory bin using integer arithmetic.
// This function operates purely on int32 integers, avoiding any slow floating point arithmetic.
//
// Educational Comment for Beginner Go Programmers:
// In integer division in Go, the fractional part is discarded (truncation towards zero).
// To prevent precision loss, we multiply the numerator by (numBins - 1) before dividing by (maxX - minX).
func GetLutIndex(x int32, minX, maxX int32, numBins int32) int32 {
	if x <= minX {
		return 0
	}
	if x >= maxX {
		return numBins - 1
	}
	return ((x - minX) * (numBins - 1)) / (maxX - minX)
}
