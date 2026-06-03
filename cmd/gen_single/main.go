// Package main provides a tool to generate single-sample datasets.
package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
)

const (
	singleSamples   = 500
	singleNoiseStd  = 0.02
	singleSeed      = 42
	singleOutputCSV = "data_single.csv"
)

// gaussianBoxMuller returns one normally distributed random value with mean 0
// and standard deviation 1 using the Box-Muller transform.
//
// Why this works:
// 1. u1 and u2 are independent values in (0, 1).
// 2. Box-Muller maps two uniform values into a Gaussian-distributed value.
// 3. We clamp u1 away from 0 because log(0) is undefined.
func gaussianBoxMuller(rng *rand.Rand) float64 {
	u1 := rng.Float64()
	if u1 <= 0.0 {
		u1 = math.SmallestNonzeroFloat64
	}
	u2 := rng.Float64()

	z0 := math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*math.Pi*u2)
	return z0
}

func main() {
	rng := rand.New(rand.NewSource(singleSeed))

	file, err := os.Create(singleOutputCSV)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to create %s: %v\n", singleOutputCSV, err)
		os.Exit(1)
	}
	defer func() { _ = file.Close() }()

	writer := csv.NewWriter(file)

	// Track ranges while generating data so we can print a useful summary.
	minX, maxX := math.Inf(1), math.Inf(-1)
	minY, maxY := math.Inf(1), math.Inf(-1)

	for i := 0; i < singleSamples; i++ {
		// x is sampled uniformly from [0, 1).
		x := rng.Float64()

		// y = x^2 + Gaussian noise with standard deviation 0.02.
		noise := gaussianBoxMuller(rng) * singleNoiseStd
		y := x*x + noise

		if x < minX {
			minX = x
		}
		if x > maxX {
			maxX = x
		}
		if y < minY {
			minY = y
		}
		if y > maxY {
			maxY = y
		}

		row := []string{
			strconv.FormatFloat(x, 'f', 6, 64),
			strconv.FormatFloat(y, 'f', 6, 64),
		}

		if err := writer.Write(row); err != nil {
			fmt.Fprintf(os.Stderr, "failed to write CSV row %d: %v\n", i, err)
			os.Exit(1)
		}
	}

	writer.Flush()
	if err := writer.Error(); err != nil {
		fmt.Fprintf(os.Stderr, "failed to finalize %s: %v\n", singleOutputCSV, err)
		os.Exit(1)
	}

	fmt.Printf("Generated %s\n", singleOutputCSV)
	fmt.Printf("rows: %d\n", singleSamples)
	fmt.Printf("x range: [%.6f, %.6f]\n", minX, maxX)
	fmt.Printf("y range: [%.6f, %.6f]\n", minY, maxY)
}
