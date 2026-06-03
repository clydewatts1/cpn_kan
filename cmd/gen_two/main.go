// Package main provides a tool to generate two-sample datasets.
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
	twoSamples  = 500
	twoNoiseStd = 0.02
	twoSeed     = 42
	twoTrainCSV = "data_two_train.csv"
	twoTestCSV  = "data_two_test.csv"
)

// gaussianBoxMuller returns one normally distributed random value with mean 0
// and standard deviation 1 using the Box-Muller transform implemented from scratch.
func gaussianBoxMuller(rng *rand.Rand) float64 {
	u1 := rng.Float64()
	if u1 <= 0.0 {
		u1 = math.SmallestNonzeroFloat64
	}
	u2 := rng.Float64()
	z0 := math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*math.Pi*u2)
	return z0
}

// sample holds one generated data point before normalisation.
type sample struct {
	x1, x2, y float64
}

func main() {
	rng := rand.New(rand.NewSource(twoSeed))

	// --- PASS 1: generate all samples into memory ---
	// We need all y values before we can normalise them, so we
	// generate everything first and write to CSV in a second pass.
	samples := make([]sample, twoSamples)

	minY, maxY := math.Inf(1), math.Inf(-1)
	minX1, maxX1 := math.Inf(1), math.Inf(-1)
	minX2, maxX2 := math.Inf(1), math.Inf(-1)

	for i := 0; i < twoSamples; i++ {
		x1 := rng.Float64()
		x2 := rng.Float64()

		noise := gaussianBoxMuller(rng) * twoNoiseStd
		//y := math.Sin(math.Pi*x1) + math.Cos(math.Pi*x2) + noise
		y := math.Sin(math.Pi*(x1+x2)) + noise

		samples[i] = sample{x1, x2, y}

		if x1 < minX1 {
			minX1 = x1
		}
		if x1 > maxX1 {
			maxX1 = x1
		}
		if x2 < minX2 {
			minX2 = x2
		}
		if x2 > maxX2 {
			maxX2 = x2
		}
		if y < minY {
			minY = y
		}
		if y > maxY {
			maxY = y
		}
	}

	// --- PASS 2: normalise y to [0, 1] and write split CSVs ---
	// y_norm = (y - minY) / (maxY - minY)
	// x1 and x2 are already in [0, 1] from rng.Float64(), no normalisation needed.
	yRange := maxY - minY
	for i := range samples {
		samples[i].y = (samples[i].y - minY) / yRange
	}

	if err := writeSampleRange(twoTrainCSV, samples[:400]); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write %s: %v\n", twoTrainCSV, err)
		os.Exit(1)
	}
	if err := writeSampleRange(twoTestCSV, samples[400:]); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write %s: %v\n", twoTestCSV, err)
		os.Exit(1)
	}

	fmt.Printf("Generated %s (%d rows)\n", twoTrainCSV, 400)
	fmt.Printf("Generated %s  (%d rows)\n", twoTestCSV, 100)
	fmt.Printf("x1 range: [%.6f, %.6f]\n", minX1, maxX1)
	fmt.Printf("x2 range: [%.6f, %.6f]\n", minX2, maxX2)
	fmt.Printf("y raw:    [%.6f, %.6f]  (before normalisation)\n", minY, maxY)
	fmt.Printf("y norm:   [0.000000, 1.000000]\n")
}

func writeSampleRange(filename string, samples []sample) error {
	file, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()

	writer := csv.NewWriter(file)
	for i, s := range samples {
		row := []string{
			strconv.FormatFloat(s.x1, 'f', 6, 64),
			strconv.FormatFloat(s.x2, 'f', 6, 64),
			strconv.FormatFloat(s.y, 'f', 6, 64),
		}
		if err := writer.Write(row); err != nil {
			return fmt.Errorf("failed to write CSV row %d: %w", i, err)
		}
	}

	writer.Flush()
	return writer.Error()
}
