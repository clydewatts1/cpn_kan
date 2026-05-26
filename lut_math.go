package main

import "math"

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
