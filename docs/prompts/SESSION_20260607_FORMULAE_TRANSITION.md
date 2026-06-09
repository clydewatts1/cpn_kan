Prompt: Implement Synthetic Data Generator (Batch Normalization)

Context:
We are upgrading the data ingestion layer of our CPN-KAN (Coloured Petri Net - Kolmogorov-Arnold Network) pipeline. Currently, we rely on reading data from CSV files (T1_LoadCSVTransition). We need to add a highly efficient, CPU-bound synthetic data generator (T1_LoadFormulaeTransition) to test the pipeline's maximum throughput and mathematically verify our spline topologies.

Objective:
Implement a memory-safe, deterministic synthetic data generator that uses a single-pass Batch Normalization approach, ensuring $O(1)$ memory usage relative to the total rows generated.

Please execute the following steps:

Step 1: Update Configuration Structs (config.go)

Refactor the configuration to use a unified data block that handles both CSV and Synthetic options. Replace any existing data configuration structs with the following:

type DataConfig struct {
	SourceTransition string `yaml:"source_transition"`
	
	// Fields for CSV Transition
	Train string `yaml:"train"`
	Test  string `yaml:"test"`
	
	// Common Fields
	Normalize bool  `yaml:"normalize"`
	BatchSize int   `yaml:"batch_size"`
	
	// Fields for Formula Transition
	TotalRows int             `yaml:"total_rows"`
	Seed      int64           `yaml:"seed"`
	XSize     int             `yaml:"X_Size"`
	YSize     int             `yaml:"Y_Size"`
	Formulae  []FormulaConfig `yaml:"formulae"`
}

type FormulaConfig struct {
	Formula    string    `yaml:"formula"`
	Parameters []float64 `yaml:"parameters"`
}


Note: Ensure this is properly nested into our main BlueprintConfig struct.

Step 2: Update Orchestrator Routing (main.go)

Locate where the data source transition is initialized. Add a switch statement based on config.Data.SourceTransition to dynamically spawn the correct goroutine:

switch config.Data.SourceTransition {
case "T1_LoadCSVTransition":
    // Keep existing CSV loader logic
    // CRITICAL: Ensure the context and channel variables match the local scope!
    err = T1LoadCSVTransition(ctx, config.Data.Train, config.Data.BatchSize, targetColIndex, flushInterval, outChan)
case "T1_LoadFormulaeTransition":
    // Call the new synthetic generator
    // CRITICAL: Ensure 'ctx' and 'outChan' match the actual variable names used in main.go
    err = T1LoadFormulaeTransition(ctx, config.Data, outChan)
default:
    log.Fatalf("Unknown source_transition: %s", config.Data.SourceTransition)
}


Step 3: Implement T1_LoadFormulaeTransition.go

Create a new file named T1_LoadFormulaeTransition.go in the same directory as main.go. Use the exact code below to ensure deterministic PRNG seeding, strict batch-level memory allocation, and idiomatic Go boundary checking:

package main

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"math/rand"
	"sync/atomic"
	"time"
)

func T1LoadFormulaeTransition(
	ctx context.Context,
	cfg DataConfig,
	out chan<- Token[ForwardPayload],
) error {
	var nextBatchID atomic.Uint64
	var nextTraceID atomic.Uint64

	// 1. Handle Seeding for Reproducibility
	seed := cfg.Seed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}

	slog.Info("T1 generating formulae data (Batch Normalization)",
		"totalRows", cfg.TotalRows,
		"batchSize", cfg.BatchSize,
		"seed", seed,
	)

	// Initialize the PRNG once
	r := rand.New(rand.NewSource(seed))

	generatedRows := 0
	for generatedRows < cfg.TotalRows {
		if err := ctx.Err(); err != nil {
			return err
		}

		currentBatchSize := cfg.BatchSize
		if remaining := cfg.TotalRows - generatedRows; remaining < cfg.BatchSize {
			currentBatchSize = remaining
		}

		// Allocate memory strictly for this batch. 
		// Note: We MUST reallocate these per loop to prevent race conditions 
		// downstream when other goroutines read the channel payloads.
		batchX := make([][]float64, currentBatchSize)
		batchYRaw := make([][]float64, currentBatchSize)
		batchYFinal := make([]float64, currentBatchSize)
		ids := make([]uint64, currentBatchSize)

		// Track bounds locally for this specific batch
		batchMinY := make([]float64, cfg.YSize)
		batchMaxY := make([]float64, cfg.YSize)
		for j := range batchMinY {
			batchMinY[j] = math.MaxFloat64
			batchMaxY[j] = -math.MaxFloat64
		}

		// --- STEP A: Generate Raw Data & Track Batch Bounds ---
		for i := 0; i < currentBatchSize; i++ {
			ids[i] = nextTraceID.Add(1)

			xVec := make([]float64, cfg.XSize)
			xSum := 0.0
			xProd := 1.0

			for j := 0; j < cfg.XSize; j++ {
				val := r.Float64()
				xVec[j] = val
				xSum += val
				xProd *= val
			}
			batchX[i] = xVec

			yVec := make([]float64, cfg.YSize)
			for j, f := range cfg.Formulae {
				if j >= cfg.YSize {
					break
				}

				var yVal float64
				p := f.Parameters

				switch f.Formula {
				case "linear":
					if len(p) >= 2 { yVal = (p[0] * xSum) + p[1] }
				case "quadratic":
					if len(p) >= 3 { yVal = (p[0] * xSum * xSum) + (p[1] * xSum) + p[2] }
				case "trig_sin":
					if len(p) >= 3 { yVal = p[0]*math.Sin(p[1]*xSum) + p[2] }
				case "multiply":
					if len(p) >= 1 { yVal = p[0] * xProd }
				case "step":
					if len(p) >= 3 {
						if xSum > p[0] {
							yVal = p[1]
						} else {
							yVal = p[2]
						}
					}
				case "gaussian":
					if len(p) >= 3 { yVal = p[0] * math.Exp(-math.Pow(xSum-p[1], 2)/p[2]) }
				case "random":
					yVal = r.Float64()
				case "zero":
					yVal = 0.0
				case "one":
					yVal = 1.0
				default:
					return fmt.Errorf("unknown formula type: %s", f.Formula)
				}

				yVec[j] = yVal

				// Update local bounds for the batch
				if yVal < batchMinY[j] { batchMinY[j] = yVal }
				if yVal > batchMaxY[j] { batchMaxY[j] = yVal }
			}
			batchYRaw[i] = yVec
		}

		// --- STEP B: Apply Batch Normalization & Stream ---
		for i := 0; i < currentBatchSize; i++ {
			var finalY float64
			for j := 0; j < cfg.YSize; j++ {
				yVal := batchYRaw[i][j]

				if cfg.Normalize {
					denom := batchMaxY[j] - batchMinY[j]
					if denom != 0 {
						yVal = (yVal - batchMinY[j]) / denom
					} else {
						// Fallback if min == max (e.g. "zero" or "one" formulas)
						yVal = 0.0 
					}
				}

				// Assign to 1D target payload signature
				if j == 0 {
					finalY = yVal
				}
			}
			batchYFinal[i] = finalY
		}

		tok := Token[ForwardPayload]{
			BatchID:  nextBatchID.Add(1),
			TraceIDs: ids,
			Payload: ForwardPayload{X: batchX, Y: batchYFinal},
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


Step 4: Add Blueprint Example

Create a new file blueprints/throughput_benchmark.yaml demonstrating the new syntax:

data:
  source_transition: "T1_LoadFormulaeTransition"
  normalize: true
  total_rows: 10000000  # 10 Million rows for stress testing
  batch_size: 1024
  seed: 42
  X_Size: 5
  Y_Size: 2
  formulae:
    - formula: "linear"
      parameters: [1.0, 2.0]       
    - formula: "quadratic"
      parameters: [1.0, 2.0, 3.0]  


Step 5: Troubleshooting Compilation Errors

If you encounter errors during implementation, address them as follows:

undefined: ctx in main.go:
This means the variable ctx does not exist in the scope where you placed the switch statement. Look at the surrounding code to find the correct context variable (it might be appCtx, runCtx, or you may need to pass context.Background()). Replace ctx with the correct variable.

undefined: T1LoadFormulaeTransition in main.go:
This happens when Go doesn't compile the new file you just created.

Ensure T1_LoadFormulaeTransition.go has package main at the top and is saved in the same directory as main.go.

Do not run go run main.go. Instead, you must use go run . or go build . so the Go compiler automatically includes all .go files in the directory.