package main

// LutWeights holds the discretized bins for a single edge.
type LutWeights struct {
	LUT      []float64
	MinX     float64
	MaxX     float64
	NumBins  int
}

// NewLutWeights initializes a linear mapping (phi(x) = x) as a warm start.
func NewLutWeights(numBins int, minX, maxX float64) *LutWeights {
	lut := make([]float64, numBins)
	for i := 0; i < numBins; i++ {
		progress := float64(i) / float64(numBins-1)
		lut[i] = minX + progress*(maxX-minX)
	}
	return &LutWeights{LUT: lut, MinX: minX, MaxX: maxX, NumBins: numBins}
}

// GetLutIndex maps a continuous input feature to an integer memory bin.
func GetLutIndex(x float64, minX, maxX float64, numBins int) int {
	if x <= minX { return 0 }
	if x >= maxX { return numBins - 1 }
	fraction := (x - minX) / (maxX - minX)
	return int(fraction * float64(numBins-1))
}
