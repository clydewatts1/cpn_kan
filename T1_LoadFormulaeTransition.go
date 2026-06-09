package main

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"math/rand/v2"
	"sync/atomic"
	"time"
)

// T1LoadFormulaeTransition is a synthetic data generator that replaces the CSV ingestion
// path for throughput testing and mathematical verification of spline topologies.
//
// It generates TotalRows samples in batches of batchSize, applying min-max batch
// normalisation to the target column when cfg.Normalise is true. Memory allocation
// is O(batchSize), not O(TotalRows), so heap growth is bounded.
//
// cfg.Seed == 0 means non-deterministic (seeded from the clock). Any non-zero
// value produces a deterministic, reproducible sequence.
func T1LoadFormulaeTransition(
	ctx context.Context,
	cfg DataConfig,
	batchSize int,
	out chan<- Token[ForwardPayload],
) error {
	var nextBatchID atomic.Uint64
	var nextTraceID atomic.Uint64

	seed := cfg.Seed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}

	slog.Info("T1 generating formulae data",
		"totalRows", cfg.TotalRows,
		"batchSize", batchSize,
		"seed", seed,
		"normalise", cfg.Normalise,
	)

	r := rand.New(rand.NewPCG(uint64(seed), 0))

	generatedRows := 0
	for generatedRows < cfg.TotalRows {
		if err := ctx.Err(); err != nil {
			return err
		}

		currentBatchSize := batchSize
		if remaining := cfg.TotalRows - generatedRows; remaining < batchSize {
			currentBatchSize = remaining
		}

		// Allocate strictly for this batch to prevent downstream race conditions
		// when other goroutines read the channel payloads.
		// We reuse the newly exported GenerateSyntheticBatch
		batchX, batchYFinal, ids, err := GenerateSyntheticBatch(cfg, currentBatchSize, r, &nextTraceID)
		if err != nil {
			return err
		}

		tok := Token[ForwardPayload]{
			BatchID:  nextBatchID.Add(1),
			TraceIDs: ids,
			Payload:  ForwardPayload{X: batchX, Y: batchYFinal},
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case out <- tok:
		}

		generatedRows += currentBatchSize
	}

	slog.Debug("T1 synthetic data generation complete", "generatedRows", generatedRows)
	return nil
}

// GenerateSyntheticBatch creates a single batch of synthetic data for either transition flows or static datasets.
func GenerateSyntheticBatch(cfg DataConfig, batchSize int, r *rand.Rand, nextTraceID *atomic.Uint64) ([][]float64, [][]float64, []uint64, error) {
	batchX := make([][]float64, batchSize)
	batchYRaw := make([][]float64, batchSize)
	ids := make([]uint64, batchSize)
	ySize := cfg.YSize
	if ySize <= 0 {
		ySize = 1
	}

	batchMinY := make([]float64, ySize)
	batchMaxY := make([]float64, ySize)
	for i := range ySize {
		batchMinY[i] = math.MaxFloat64
		batchMaxY[i] = -math.MaxFloat64
	}

	evalFormula := func(f FormulaConfig, xSum, xProd float64) (float64, error) {
		p := f.Parameters
		switch f.Formula {
		case "linear":
			return (p[0] * xSum) + p[1], nil
		case "quadratic":
			return (p[0] * xSum * xSum) + (p[1] * xSum) + p[2], nil
		case "trig_sin":
			return p[0]*math.Sin(p[1]*xSum) + p[2], nil
		case "multiply":
			return p[0] * xProd, nil
		case "step":
			if xSum > p[0] {
				return p[1], nil
			}
			return p[2], nil
		case "gaussian":
			return p[0] * math.Exp(-math.Pow(xSum-p[1], 2)/p[2]), nil
		case "random":
			return r.Float64(), nil
		case "zero":
			return 0.0, nil
		case "one":
			return 1.0, nil
		default:
			return 0, fmt.Errorf("GenerateSyntheticBatch: unknown formula type %q", f.Formula)
		}
	}

	// --- STEP A: Generate raw data and track batch bounds ---
	for i := range batchSize {
		if nextTraceID != nil {
			ids[i] = nextTraceID.Add(1)
		} else {
			ids[i] = 0 // TraceIDs typically aren't needed for static validation datasets
		}

		xVec := make([]float64, cfg.XSize)
		var xSum, xProd float64
		xProd = 1.0
		for j := range cfg.XSize {
			val := r.Float64()
			xVec[j] = val
			xSum += val
			xProd *= val
		}
		batchX[i] = xVec

		yVec := make([]float64, ySize)
		for outIdx := range ySize {
			yVal, err := evalFormula(cfg.Formulae[outIdx], xSum, xProd)
			if err != nil {
				return nil, nil, nil, err
			}
			yVec[outIdx] = yVal
			if yVal < batchMinY[outIdx] {
				batchMinY[outIdx] = yVal
			}
			if yVal > batchMaxY[outIdx] {
				batchMaxY[outIdx] = yVal
			}
		}

		batchYRaw[i] = yVec
	}

	// --- STEP B: Apply batch normalisation and build final Y slice ---
	batchYFinal := make([][]float64, batchSize)
	for i, rawVec := range batchYRaw {
		yVec := make([]float64, ySize)
		for outIdx := range ySize {
			yVal := rawVec[outIdx]
			if cfg.Normalise {
				denom := batchMaxY[outIdx] - batchMinY[outIdx]
				if denom != 0 {
					yVal = (yVal - batchMinY[outIdx]) / denom
				} else {
					yVal = 0.0
				}
			}
			yVec[outIdx] = yVal
		}
		batchYFinal[i] = yVec
	}

	return batchX, batchYFinal, ids, nil
}
