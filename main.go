package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

func resultPath(dir, prefix, filename string) string {
	if prefix == "" {
		return filepath.Join(dir, filename)
	}
	return filepath.Join(dir, prefix+"_"+filename)
}

func printStartupBanner(cfg *Config, configPath, outputPrefix string) {
	outputPattern := cfg.Output.ResultsDir + "/*"
	if outputPrefix != "" {
		outputPattern = filepath.Join(cfg.Output.ResultsDir, outputPrefix+"_*")
	}

	fmt.Println("╔══════════════════════════════════════════════════════════════╗")
	fmt.Println("║  KAN-CPN Engine                                              ║")
	fmt.Println("╠══════════════════════════════════════════════════════════════╣")
	fmt.Printf("║  Blueprint   : %s  v%s\n", cfg.Blueprint.Name, cfg.Blueprint.Version)
	fmt.Printf("║  Description : %s\n", cfg.Blueprint.Description)
	fmt.Printf("║  Config file : %s\n", configPath)
	fmt.Println("╠══════════════════════════════════════════════════════════════╣")
	fmt.Printf("║  Architecture: %v\n", cfg.Network.Layers)
	if cfg.Blueprint.Mode != "lut" {
		fmt.Printf("║  Splines     : gridSize=%d  order=%d  maxGridSize=%d\n",
			cfg.Splines.GridSize, cfg.Splines.Order, cfg.Splines.MaxGridSize)
		fmt.Printf("║  Adaptation  : minGridSize=%d  lrScale=%.2f  reduceThreshold=%.2f\n",
			cfg.Splines.MinGridSize, cfg.Splines.LRScaleOnExtend, cfg.Splines.ReduceThreshold)
		fmt.Printf("║  Cooldown    : gridCooldownCycles=%d\n", cfg.Splines.GridCooldown)
	}
	fmt.Printf("║  Training    : lr=%.4f  maxCycles=%d  minCycles=%d\n",
		cfg.Training.LearningRate, cfg.Training.MaxCycles, cfg.Training.MinCycles)
	fmt.Printf("║  Data        : %s / %s\n", cfg.Data.Train, cfg.Data.Test)
	fmt.Printf("║  Output      : %s\n", outputPattern)
	fmt.Println("╚══════════════════════════════════════════════════════════════╝")
}

// isOverridden reports whether the config file contains an explicit override
// entry for a given edge ID. Used only for startup diagnostics.
func isOverridden(cfg *Config, edgeID string) bool {
	_, ok := cfg.Edges[edgeID]
	return ok
}

func printResolvedEdgeConfigs(cfg *Config, edges [6]ResolvedEdgeConfig) {
	if cfg.Blueprint.Mode == "lut" {
		// In LUT mode, GridSize and Order are B-spline concepts that don't apply.
		// The meaningful capacity parameter is LutBins — the number of discrete memory slots.
		fmt.Println("[Edge Config]  EdgeID   LutBins  LR")
		fmt.Println("[Edge Config]  ------   -------  ----------")
		for _, e := range edges {
			marker := ""
			if isOverridden(cfg, e.EdgeID) {
				marker = " *"
			}
			fmt.Printf("[Edge Config]  %-6s   %-7d  %.6f%s\n",
				e.EdgeID, e.LutBins, e.LearningRate, marker)
		}
	} else {
		fmt.Println("[Edge Config]  EdgeID   GridSize  Order  MaxGrid  LR")
		fmt.Println("[Edge Config]  ------   --------  -----  -------  ----------")
		for _, e := range edges {
			marker := ""
			if isOverridden(cfg, e.EdgeID) {
				marker = " *"
			}
			fmt.Printf("[Edge Config]  %-6s   %-8d  %-5d  %-7d  %.6f%s\n",
				e.EdgeID, e.GridSize, e.Order, e.MaxGridSize, e.LearningRate, marker)
		}
	}
	fmt.Println("[Edge Config]  * = overridden from default")
}

// extendAllWeights applies per-edge grid extension respecting each edge's
// own MaxGridSize. Edges already at max are skipped.
func extendAllWeights(
	edges [6]ResolvedEdgeConfig,
	lrScale float64,
	extends [6]chan GridExtendRequest,
) (updated [6]ResolvedEdgeConfig, anyExtended bool) {
	updated = edges
	replyTo := make(chan SplineWeights, 1)

	for i, ext := range extends {
		newSize := updated[i].GridSize * 2
		if newSize > updated[i].MaxGridSize {
			newSize = updated[i].MaxGridSize
		}
		if newSize == updated[i].GridSize {
			continue
		}

		ext <- GridExtendRequest{NewGridSize: newSize, ReplyTo: replyTo}
		<-replyTo

		oldSize := updated[i].GridSize
		oldLR := updated[i].LearningRate
		updated[i].GridSize = newSize
		if lrScale > 0 {
			updated[i].LearningRate = oldLR * lrScale
		}
		fmt.Printf("\n[Grid Extension:%s] %d -> %d intervals. Basis weights: %d -> %d. LR: %.6f -> %.6f\n",
			updated[i].EdgeID,
			oldSize,
			newSize,
			oldSize+updated[i].Order,
			newSize+updated[i].Order,
			oldLR,
			updated[i].LearningRate,
		)

		anyExtended = true
	}

	return updated, anyExtended
}

// reduceAllWeights applies per-edge grid reduction respecting each edge's
// own MinGridSize. Edges already at min are skipped.
func reduceAllWeights(
	edges [6]ResolvedEdgeConfig,
	lrScaleOnExtend float64,
	reduces [6]chan GridReduceRequest,
) (updated [6]ResolvedEdgeConfig, anyReduced bool) {
	updated = edges
	replyTo := make(chan SplineWeights, 1)
	for i, red := range reduces {
		newSize := updated[i].GridSize / 2
		if newSize < updated[i].MinGridSize {
			newSize = updated[i].MinGridSize
		}
		if newSize == updated[i].GridSize {
			continue
		}

		red <- GridReduceRequest{NewGridSize: newSize, ReplyTo: replyTo}
		<-replyTo

		oldSize := updated[i].GridSize
		oldLR := updated[i].LearningRate
		updated[i].GridSize = newSize
		if lrScaleOnExtend > 0 {
			updated[i].LearningRate = oldLR / lrScaleOnExtend
		}

		fmt.Printf("\n[Grid Reduction:%s] %d -> %d intervals. Basis weights: %d -> %d. LR: %.6f -> %.6f\n",
			updated[i].EdgeID,
			oldSize,
			newSize,
			oldSize+updated[i].Order,
			newSize+updated[i].Order,
			oldLR,
			updated[i].LearningRate,
		)

		anyReduced = true
	}

	return updated, anyReduced
}

func anyEdgeCanExtend(edges [6]ResolvedEdgeConfig) bool {
	for _, e := range edges {
		if e.GridSize < e.MaxGridSize {
			return true
		}
	}
	return false
}

func anyEdgeCanReduce(edges [6]ResolvedEdgeConfig) bool {
	for _, e := range edges {
		if e.GridSize > e.MinGridSize {
			return true
		}
	}
	return false
}

func main() {
	dataFlag := flag.String("data", "data.csv", "dataset CSV filename")
	shortDFlag := flag.String("d", "", "dataset CSV filename (shorthand)")
	testFlag := flag.String("test", "", "test dataset CSV filename (optional)")
	configFlag := flag.String("config", "network_config.yaml", "path to YAML config file")
	flag.Parse()

	cfg, err := LoadConfig(*configFlag)
	if err != nil {
		fmt.Printf("Configuration error: %v\n", err)
		os.Exit(1)
	}

	// Educational Comment for Beginner Go Programmers:
	// Here, we assign the `Verbose` boolean value from our parsed configuration struct (`cfg.Training.Verbose`)
	// to the global package-level variable `verbose` (defined in logging.go).
	// Since both main.go and logging.go belong to "package main", main.go has direct access to it.
	// This activates or deactivates detailed token-level logging across all files in the project.
	verbose = cfg.Training.Verbose

	if *shortDFlag != "" {
		cfg.Data.Train = *shortDFlag
	} else if *dataFlag != "data.csv" {
		cfg.Data.Train = *dataFlag
	}
	if *testFlag != "" {
		cfg.Data.Test = *testFlag
	}

	outputPrefix := resolvePrefix(cfg)
	printStartupBanner(cfg, *configFlag, outputPrefix)

	e00 := ResolveEdge(cfg, "L1_00")
	e01 := ResolveEdge(cfg, "L1_01")
	e10 := ResolveEdge(cfg, "L1_10")
	e11 := ResolveEdge(cfg, "L1_11")
	e20 := ResolveEdge(cfg, "L2_00")
	e21 := ResolveEdge(cfg, "L2_10")
	edgeStates := [6]ResolvedEdgeConfig{e00, e01, e10, e11, e20, e21}
	printResolvedEdgeConfigs(cfg, edgeStates)

	// Preserve representative values for logging/output compatibility.
	// Runtime behavior uses edgeStates directly.
	currentGridSize := edgeStates[0].GridSize
	currentLearningRate := edgeStates[0].LearningRate
	initialGridSize := currentGridSize

	dataFilename := cfg.Data.Train
	totalRows, err := countCSVRows(dataFilename)
	if err != nil {
		fmt.Printf("Engine Failed: %v\n", err)
		return
	}
	if totalRows == 0 {
		fmt.Printf("Engine Failed: dataset %s contains no rows\n", dataFilename)
		return
	}

	rows, err := loadCSVRows(dataFilename)
	if err != nil {
		fmt.Printf("Engine Failed: %v\n", err)
		return
	}

	var testRows []csvRow
	if cfg.Data.Test != "" {
		testTotalRows, err := countCSVRows(cfg.Data.Test)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
		if testTotalRows == 0 {
			fmt.Printf("Engine Failed: dataset %s contains no rows\n", cfg.Data.Test)
			return
		}
		testRows, err = loadCSVRows(cfg.Data.Test)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
	}

	fmt.Printf("Dataset: %s (%d rows)\n", dataFilename, totalRows)

	// Layer-1 receives raw x features in [0,1]. Layer-2 receives hidden activations
	// that can be substantially larger, so we estimate a data-driven domain.
	h0Min, h0Max, h1Min, h1Max := estimateHiddenRange(rows)
	marginFraction := 0.10
	expand := func(minV, maxV float64) (float64, float64) {
		span := maxV - minV
		if span <= 0 {
			span = 1.0
		}
		margin := marginFraction * span
		return minV - margin, maxV + margin
	}
	h0DomainMin, h0DomainMax := expand(h0Min, h0Max)
	h1DomainMin, h1DomainMax := expand(h1Min, h1Max)

	initialW00 := NewSplineWeights(edgeStates[0].GridSize, edgeStates[0].Order, 0.0, 1.0)
	initialW01 := NewSplineWeights(edgeStates[1].GridSize, edgeStates[1].Order, 0.0, 1.0)
	initialW10 := NewSplineWeights(edgeStates[2].GridSize, edgeStates[2].Order, 0.0, 1.0)
	initialW11 := NewSplineWeights(edgeStates[3].GridSize, edgeStates[3].Order, 0.0, 1.0)
	initialW20 := NewSplineWeights(edgeStates[4].GridSize, edgeStates[4].Order, h0DomainMin, h0DomainMax)
	initialW21 := NewSplineWeights(edgeStates[5].GridSize, edgeStates[5].Order, h1DomainMin, h1DomainMax)

	buildLut := func(edge ResolvedEdgeConfig, minX, maxX float64) *LutWeights {
		bins := edge.LutBins
		if bins == 0 {
			bins = 256
		}
		if edge.LutMinX != nil {
			minX = *edge.LutMinX
		}
		if edge.LutMaxX != nil {
			maxX = *edge.LutMaxX
		}
		// Default to 12 bits precision for integer quantization scale shift
		return NewLutWeights(bins, minX, maxX, 12)
	}

	initialLut00 := buildLut(edgeStates[0], 0.0, 1.0)
	initialLut01 := buildLut(edgeStates[1], 0.0, 1.0)
	initialLut10 := buildLut(edgeStates[2], 0.0, 1.0)
	initialLut11 := buildLut(edgeStates[3], 0.0, 1.0)
	initialLut20 := buildLut(edgeStates[4], h0DomainMin, h0DomainMax)
	initialLut21 := buildLut(edgeStates[5], h1DomainMin, h1DomainMax)

	trainMSEHistory := make([]float64, cfg.Training.MaxCycles+1)
	trainMSEHistory[0] = computeMSE(rows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)

	// Track which grid size was active at each cycle for clear logging.
	gridSizeHistory := make([]int, cfg.Training.MaxCycles+1)
	gridSizeHistory[0] = currentGridSize
	gridEventHistory := make([]string, cfg.Training.MaxCycles+1)
	gridEventHistory[0] = "init"

	var testMSEHistory []float64
	if testRows != nil {
		testMSEHistory = make([]float64, cfg.Training.MaxCycles+1)
		testMSEHistory[0] = computeMSE(testRows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)
	}

	fmt.Printf("\n--- Multi-Cycle Training: convergence detection enabled ---\n")
	if testRows != nil {
		fmt.Printf("[Cycle 0 | grid=%d] Train MSE: %.6f  Test MSE: %.6f (baseline)\n", currentGridSize, trainMSEHistory[0], testMSEHistory[0])
	} else {
		fmt.Printf("[Cycle 0 | grid=%d] Initial MSE: %.6f (baseline)\n", currentGridSize, trainMSEHistory[0])
	}

	// Six persistent weight places, one per edge:
	// w00 (x0->h0), w01 (x0->h1), w10 (x1->h0), w11 (x1->h1), w20 (h0->out), w21 (h1->out)
	pw00Reads := make(chan WeightReadRequest, 20)
	pw00Updates := make(chan WeightUpdateRequest, 20)
	pw00Extends := make(chan GridExtendRequest, 1)
	pw00Reduces := make(chan GridReduceRequest, 1)
	pw01Reads := make(chan WeightReadRequest, 20)
	pw01Updates := make(chan WeightUpdateRequest, 20)
	pw01Extends := make(chan GridExtendRequest, 1)
	pw01Reduces := make(chan GridReduceRequest, 1)
	pw10Reads := make(chan WeightReadRequest, 20)
	pw10Updates := make(chan WeightUpdateRequest, 20)
	pw10Extends := make(chan GridExtendRequest, 1)
	pw10Reduces := make(chan GridReduceRequest, 1)
	pw11Reads := make(chan WeightReadRequest, 20)
	pw11Updates := make(chan WeightUpdateRequest, 20)
	pw11Extends := make(chan GridExtendRequest, 1)
	pw11Reduces := make(chan GridReduceRequest, 1)
	pw20Reads := make(chan WeightReadRequest, 20)
	pw20Updates := make(chan WeightUpdateRequest, 20)
	pw20Extends := make(chan GridExtendRequest, 1)
	pw20Reduces := make(chan GridReduceRequest, 1)
	pw21Reads := make(chan WeightReadRequest, 20)
	pw21Updates := make(chan WeightUpdateRequest, 20)
	pw21Extends := make(chan GridExtendRequest, 1)
	pw21Reduces := make(chan GridReduceRequest, 1)

	go P_W_SplineWeightPlace(0, initialW00, initialLut00, pw00Reads, pw00Updates, pw00Extends, pw00Reduces)
	go P_W_SplineWeightPlace(1, initialW01, initialLut01, pw01Reads, pw01Updates, pw01Extends, pw01Reduces)
	go P_W_SplineWeightPlace(2, initialW10, initialLut10, pw10Reads, pw10Updates, pw10Extends, pw10Reduces)
	go P_W_SplineWeightPlace(3, initialW11, initialLut11, pw11Reads, pw11Updates, pw11Extends, pw11Reduces)
	go P_W_SplineWeightPlace(4, initialW20, initialLut20, pw20Reads, pw20Updates, pw20Extends, pw20Reduces)
	go P_W_SplineWeightPlace(5, initialW21, initialLut21, pw21Reads, pw21Updates, pw21Extends, pw21Reduces)

	actualCycles := 0
	converged := false
	lastGridEventCycle := -cfg.Splines.GridCooldown

	// gapHistory is a rolling window slice that stores the generalization gap
	// values (testMSE - trainMSE) / trainMSE for the last 5 cycles.
	// We use a slice here because Go slices are lightweight, dynamically-sized
	// views into an underlying array, making them ideal for managing a sliding window.
	// We pre-allocate a capacity of 5 to avoid slice re-allocation overhead as elements
	// are appended.
	gapHistory := make([]float64, 0, 5)

	for cycle := 1; cycle <= cfg.Training.MaxCycles; cycle++ {
		gridEventHistory[cycle] = "none"
		canGridAdapt := (cycle - lastGridEventCycle) >= cfg.Splines.GridCooldown
		err := runTrainingCycle(
			cycle,
			cfg.Training.MaxCycles,
			edgeStates,
			dataFilename,
			totalRows,
			pw00Reads,
			pw00Updates,
			pw01Reads,
			pw01Updates,
			pw10Reads,
			pw10Updates,
			pw11Reads,
			pw11Updates,
			pw20Reads,
			pw20Updates,
			pw21Reads,
			pw21Updates,
			cfg.Blueprint.Mode,
		)
		if err != nil {
			fmt.Printf("Engine Failed at cycle %d: %v\n", cycle, err)
			return
		}

		// After each cycle, snapshot the learned weights and evaluate MSE.
		// In "lut" mode we read the LUT bins; in "bspline" mode we read the B-spline knots.
		// cycleW* are declared here at outer scope so the grid-adapt diagnostic functions below
		// can access them in bspline mode. In lut mode they remain nil and are never used.
		var cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21 *SplineWeights
		var trainMSE float64
		if cfg.Blueprint.Mode == "lut" {
			cycleLut00 := readLutSnapshot(pw00Reads)
			cycleLut01 := readLutSnapshot(pw01Reads)
			cycleLut10 := readLutSnapshot(pw10Reads)
			cycleLut11 := readLutSnapshot(pw11Reads)
			cycleLut20 := readLutSnapshot(pw20Reads)
			cycleLut21 := readLutSnapshot(pw21Reads)
			trainMSE = computeMSELut(rows, cycleLut00, cycleLut01, cycleLut10, cycleLut11, cycleLut20, cycleLut21)
		} else {
			cycleW00 = readWeightSnapshot(pw00Reads)
			cycleW01 = readWeightSnapshot(pw01Reads)
			cycleW10 = readWeightSnapshot(pw10Reads)
			cycleW11 = readWeightSnapshot(pw11Reads)
			cycleW20 = readWeightSnapshot(pw20Reads)
			cycleW21 = readWeightSnapshot(pw21Reads)
			trainMSE = computeMSE(rows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
		}

		trainMSEHistory[cycle] = trainMSE
		gridSizeHistory[cycle] = currentGridSize


		var testMSE float64
		if testRows != nil {
			if cfg.Blueprint.Mode == "lut" {
				cycleLut00 := readLutSnapshot(pw00Reads)
				cycleLut01 := readLutSnapshot(pw01Reads)
				cycleLut10 := readLutSnapshot(pw10Reads)
				cycleLut11 := readLutSnapshot(pw11Reads)
				cycleLut20 := readLutSnapshot(pw20Reads)
				cycleLut21 := readLutSnapshot(pw21Reads)
				testMSE = computeMSELut(testRows, cycleLut00, cycleLut01, cycleLut10, cycleLut11, cycleLut20, cycleLut21)
			} else {
				cycleW00 := readWeightSnapshot(pw00Reads)
				cycleW01 := readWeightSnapshot(pw01Reads)
				cycleW10 := readWeightSnapshot(pw10Reads)
				cycleW11 := readWeightSnapshot(pw11Reads)
				cycleW20 := readWeightSnapshot(pw20Reads)
				cycleW21 := readWeightSnapshot(pw21Reads)
				testMSE = computeMSE(testRows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
			}
			testMSEHistory[cycle] = testMSE

			// If testing data is available and training loss is positive, calculate the generalization gap.
			// The generalization gap measures how much better the model performs on the training data than
			// on unseen testing data. A rising generalization gap is a classic indicator of overfitting.
			if trainMSE > 0 {
				genGap := (testMSE - trainMSE) / trainMSE
				gapHistory = append(gapHistory, genGap)

				// Keep only the most recent 5 cycles of history to create a rolling window.
				// In Go, slicing a slice using [1:] returns a new slice pointing to index 1 of the same
				// underlying array, effectively dropping the oldest element (index 0) without copying the data.
				if len(gapHistory) > 5 {
					gapHistory = gapHistory[1:]
				}
			}
		}

		actualCycles = cycle

		prevMSE := trainMSEHistory[cycle-1]
		reduction := 0.0
		if prevMSE > 0 {
			reduction = (prevMSE - trainMSE) / prevMSE * 100
		}

		arrow := "↓"
		if trainMSE > prevMSE {
			arrow = "↑"
		} else if math.Abs(trainMSE-prevMSE) < 1e-9 {
			arrow = "→"
		}

		if testRows != nil {
			if cfg.Blueprint.Mode == "lut" {
				fmt.Printf("[Cycle %d/%d | bins=%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train)\n",
					cycle, cfg.Training.MaxCycles, edgeStates[0].LutBins, trainMSE, testMSE, arrow, math.Abs(reduction))
			} else {
				fmt.Printf("[Cycle %d/%d | grid=%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train)\n",
					cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, testMSE, arrow, math.Abs(reduction))
			}

			if trainMSE > 0 && anyEdgeCanReduce(edgeStates) {
				// Compute the average generalization gap over the rolling history window.
				// This acts as a low-pass filter to smooth out temporary spikes in loss.
				var avgGap float64
				if len(gapHistory) > 0 {
					var sum float64
					for _, g := range gapHistory {
						sum += g
					}
					avgGap = sum / float64(len(gapHistory))
				} else {
					avgGap = (testMSE - trainMSE) / trainMSE
				}

				if avgGap > cfg.Splines.ReduceThreshold && canGridAdapt {
					if cfg.Blueprint.Mode != "lut" {
						diag := collectHiddenDomainDiagnostics(rows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
						fmt.Printf("[Hidden Domain Check @ cycle %d] h0=[%.6f, %.6f], h1=[%.6f, %.6f], layer2_0=[%.6f, %.6f] out=%.2f%%, layer2_1=[%.6f, %.6f] out=%.2f%%\n",
							cycle, diag.h0Min, diag.h0Max, diag.h1Min, diag.h1Max,
							diag.h0DomainLo, diag.h0DomainHi, diag.h0OutPct,
							diag.h1DomainLo, diag.h1DomainHi, diag.h1OutPct)
					}

					// Print the current gap alongside the rolling average to make it clear that the trigger is gated.
					fmt.Printf("[Overfitting at cycle %d] rolling avgGap=%.2f%% (current genGap=%.2f%%) > threshold=%.2f%%. Reducing grid...\n",
						cycle, avgGap*100, ((testMSE-trainMSE)/trainMSE)*100, cfg.Splines.ReduceThreshold*100)

					edgeStates, reduced := reduceAllWeights(
						edgeStates,
						cfg.Splines.LRScaleOnExtend,
						[6]chan GridReduceRequest{pw00Reduces, pw01Reduces, pw10Reduces, pw11Reduces, pw20Reduces, pw21Reduces},
					)
					if !reduced {
						continue
					}
					currentGridSize = edgeStates[0].GridSize
					currentLearningRate = edgeStates[0].LearningRate
					gridEventHistory[cycle] = "reduce"
					lastGridEventCycle = cycle

					// Reset the rolling gap history because we have reduced the grid resolution.
					// Slicing to clear or allocating a fresh slice resets our tracking for the new grid configuration.
					gapHistory = make([]float64, 0, 5)
					continue
				}
			}
		} else {
			if cfg.Blueprint.Mode == "lut" {
				fmt.Printf("[Cycle %d/%d | bins=%d] MSE: %.6f  (%s %.2f%% from previous)\n",
					cycle, cfg.Training.MaxCycles, edgeStates[0].LutBins, trainMSE, arrow, math.Abs(reduction))
			} else {
				fmt.Printf("[Cycle %d/%d | grid=%d] MSE: %.6f  (%s %.2f%% from previous)\n",
					cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, arrow, math.Abs(reduction))
			}
		}

		if cycle >= cfg.Training.MinCycles && prevMSE > 0 {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement >= 0 && improvement < cfg.Training.ConvergenceEps {
				// Three-way branch: grid extend, continue training, or final convergence
				if anyEdgeCanExtend(edgeStates) && canGridAdapt {
					// Grid extension: extend to finer resolution and continue training
					if cfg.Blueprint.Mode != "lut" {
						diag := collectHiddenDomainDiagnostics(rows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
						fmt.Printf("[Hidden Domain Check @ cycle %d] h0=[%.6f, %.6f], h1=[%.6f, %.6f], layer2_0=[%.6f, %.6f] out=%.2f%%, layer2_1=[%.6f, %.6f] out=%.2f%%\n",
							cycle, diag.h0Min, diag.h0Max, diag.h1Min, diag.h1Max,
							diag.h0DomainLo, diag.h0DomainHi, diag.h0OutPct,
							diag.h1DomainLo, diag.h1DomainHi, diag.h1OutPct)
					}
					if cfg.Blueprint.Mode == "lut" {
						fmt.Printf("[Converged at cycle %d on bins=%d] Extending bins...\n",
							cycle, edgeStates[0].LutBins)
					} else {
						fmt.Printf("[Converged at cycle %d on gridSize=%d] Extending grid...\n",
							cycle, currentGridSize)
					}
					edgeStates, extended := extendAllWeights(
						edgeStates,
						cfg.Splines.LRScaleOnExtend,
						[6]chan GridExtendRequest{pw00Extends, pw01Extends, pw10Extends, pw11Extends, pw20Extends, pw21Extends},
					)
					if !extended {
						continue
					}
					currentGridSize = edgeStates[0].GridSize
					currentLearningRate = edgeStates[0].LearningRate
					gridEventHistory[cycle] = "extend"
					lastGridEventCycle = cycle
					// Reset convergence tracking: measure improvement from this new baseline
					prevMSE = trainMSE

					// Reset the rolling gap history because we have extended the grid resolution.
					// A fresh grid setup acts as a new training baseline, so we discard previous history.
					gapHistory = make([]float64, 0, 5)
					continue
				}
				// Final convergence: grid is at maximum resolution
				if cfg.Blueprint.Mode == "lut" {
					fmt.Printf("\n[Converged at cycle %d] bins=%d (maximum). Training complete.\n",
						cycle, edgeStates[0].LutBins)
				} else {
					fmt.Printf("\n[Converged at cycle %d] gridSize=%d (maximum). Training complete.\n",
						cycle, currentGridSize)
				}
				converged = true
				break
			}
		}

		if cycle >= cfg.Training.MaxCycles {
			fmt.Printf("\n[Max cycles reached] Stopped at cycle %d\n", cfg.Training.MaxCycles)
			break
		}
	}

	finalTrain := trainMSEHistory[actualCycles]
	finalGrid := gridSizeHistory[actualCycles]
	finalTest := 0.0
	if testRows != nil {
		finalTest = testMSEHistory[actualCycles]
	}

	fmt.Println("\n--- Final MSE History ---")
	if testRows != nil {
		if cfg.Blueprint.Mode == "lut" {
			fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f  (bins=%d)\n", trainMSEHistory[0], testMSEHistory[0], edgeStates[0].LutBins)
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (bins=%d)\n", cycle, trainMSEHistory[cycle], testMSEHistory[cycle], edgeStates[0].LutBins)
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (%.2f%% train improvement, bins=%d)\n",
					cycle, trainMSEHistory[cycle], testMSEHistory[cycle], reduction, edgeStates[0].LutBins)
			}
		} else {
			fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f  (grid=%d)\n", trainMSEHistory[0], testMSEHistory[0], gridSizeHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (grid=%d)\n", cycle, trainMSEHistory[cycle], testMSEHistory[cycle], gridSizeHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (%.2f%% train improvement, grid=%d)\n",
					cycle, trainMSEHistory[cycle], testMSEHistory[cycle], reduction, gridSizeHistory[cycle])
			}
		}

		gap := 0.0
		if finalTrain > 0 {
			gap = (finalTest - finalTrain) / finalTrain * 100
		}
		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		fmt.Printf("Final test  MSE: %.6f\n", finalTest)
		if cfg.Blueprint.Mode == "lut" {
			// In LUT mode, report the bin count — the actual capacity parameter.
			// GridSize is a B-spline concept and is not meaningful here.
			fmt.Printf("Final lut_bins: %d\n", edgeStates[0].LutBins)
		} else {
			fmt.Printf("Final gridSize: %d\n", finalGrid)
		}
		fmt.Printf("Generalisation gap: %.2f%%   (test MSE - train MSE) / train MSE * 100\n", gap)
	} else {
		if cfg.Blueprint.Mode == "lut" {
			fmt.Printf("Cycle 0 (initial):   %.6f  (bins=%d)\n", trainMSEHistory[0], edgeStates[0].LutBins)
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             %.6f  (bins=%d)\n", cycle, trainMSEHistory[cycle], edgeStates[0].LutBins)
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement, bins=%d)\n", cycle, trainMSEHistory[cycle], reduction, edgeStates[0].LutBins)
			}
		} else {
			fmt.Printf("Cycle 0 (initial):   %.6f  (grid=%d)\n", trainMSEHistory[0], gridSizeHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             %.6f  (grid=%d)\n", cycle, trainMSEHistory[cycle], gridSizeHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement, grid=%d)\n", cycle, trainMSEHistory[cycle], reduction, gridSizeHistory[cycle])
			}
		}

		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		if cfg.Blueprint.Mode == "lut" {
			fmt.Printf("Final lut_bins: %d\n", edgeStates[0].LutBins)
		} else {
			fmt.Printf("Final gridSize: %d\n", finalGrid)
		}
	}

	// Pass weight read channels to writeResultsOutputs.
	// Fresh weights will be read from P_W goroutines at export time,
	// ensuring we capture the current state after final grid extension.
	writeResultsOutputs(
		cfg,
		outputPrefix,
		dataFilename,
		cfg.Data.Test,
		rows,
		testRows,
		totalRows,
		initialGridSize,
		finalGrid,
		actualCycles,
		converged,
		trainMSEHistory,
		testMSEHistory,
		gridSizeHistory,
		gridEventHistory,
		testRows != nil,
		currentLearningRate,
		pw00Reads,
		pw01Reads,
		pw10Reads,
		pw11Reads,
		pw20Reads,
		pw21Reads,
	)

	close(pw00Reads)
	close(pw00Updates)
	close(pw00Extends)
	close(pw00Reduces)
	close(pw01Reads)
	close(pw01Updates)
	close(pw01Extends)
	close(pw01Reduces)
	close(pw10Reads)
	close(pw10Updates)
	close(pw10Extends)
	close(pw10Reduces)
	close(pw11Reads)
	close(pw11Updates)
	close(pw11Extends)
	close(pw11Reduces)
	close(pw20Reads)
	close(pw20Updates)
	close(pw20Extends)
	close(pw20Reduces)
	close(pw21Reads)
	close(pw21Updates)
	close(pw21Extends)
	close(pw21Reduces)
	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}

func runTrainingCycle(
	cycle, numCycles int,
	edges [6]ResolvedEdgeConfig,
	dataFilename string,
	totalRows int,
	pw00Reads chan WeightReadRequest,
	pw00Updates chan WeightUpdateRequest,
	pw01Reads chan WeightReadRequest,
	pw01Updates chan WeightUpdateRequest,
	pw10Reads chan WeightReadRequest,
	pw10Updates chan WeightUpdateRequest,
	pw11Reads chan WeightReadRequest,
	pw11Updates chan WeightUpdateRequest,
	pw20Reads chan WeightReadRequest,
	pw20Updates chan WeightUpdateRequest,
	pw21Reads chan WeightReadRequest,
	pw21Updates chan WeightUpdateRequest,
	mode string,
) error {
	fmt.Printf("\n--- Running Cycle %d/%d ---\n", cycle, numCycles)

	// Phase 4: P1 is now a generic *DataPlace[KanBatch] — a thin buffered channel
	// wrapper. No goroutine is needed; backpressure is provided by the channel buffer.
	// capacity=10 means T1 can stage up to 10 full batches (10 × batchSize rows)
	// before the CSV reader is paused — tune this for your disk/CPU ratio.
	p1Place := NewP1RawDataPlace(10)

	// Phase 3: T1 now flushes rows in micro-batches (batchSize=256) rather than
	// one RawData send per row. Channel round-trips drop from totalRows to
	// ceil(totalRows/256). T1 blocks on p1Place.Queue when the buffer is full.
	// batchSize=256 is tunable — larger batches = fewer channel sends, higher
	// per-token latency; smaller batches = faster first-token delivery.
	const batchSize = 256
	err := T1_LoadCSVTransition(dataFilename, batchSize, p1Place.Queue)
	if err != nil {
		return fmt.Errorf("T1 failed: %w", err)
	}
	// Close the queue so T2's range loop terminates after the last batch is drained.
	close(p1Place.Queue)

	s2Ingress := make(chan Envelope, 10)
	s2Requests := make(chan TokenRequest, 10)
	go P2_SmartPlace(s2Ingress, s2Requests)

	s3_0_Ingress := make(chan Envelope, 10)
	s3_0_Requests := make(chan TokenRequest, 10)
	go S3_SharedFeaturePlace(0, s3_0_Ingress, s3_0_Requests, 2)

	s3_1_Ingress := make(chan Envelope, 10)
	s3_1_Requests := make(chan TokenRequest, 10)
	go S3_SharedFeaturePlace(1, s3_1_Ingress, s3_1_Requests, 2)

	s3Ingresses := []chan<- Envelope{s3_0_Ingress, s3_1_Ingress}

	// S10 has four layer-1 backprop readers in this architecture, so requests use a larger buffer.
	s10Ingress := make(chan Envelope, 20)
	s10Requests := make(chan TokenRequest, 20)
	go S10_TestDataPlace(s10Ingress, s10Requests)

	pH0Ingress := make(chan Envelope, 20)
	pH0Requests := make(chan TokenRequest, 20)
	go P_H_HiddenPlace(0, pH0Ingress, pH0Requests, 2)

	pH1Ingress := make(chan Envelope, 20)
	pH1Requests := make(chan TokenRequest, 20)
	go P_H_HiddenPlace(1, pH1Ingress, pH1Requests, 2)

	pH0VaultIngress := make(chan Envelope, 20)
	pH0VaultRequests := make(chan TokenRequest, 20)
	go P_H_VaultPlace(0, pH0VaultIngress, pH0VaultRequests)

	pH1VaultIngress := make(chan Envelope, 20)
	pH1VaultRequests := make(chan TokenRequest, 20)
	go P_H_VaultPlace(1, pH1VaultIngress, pH1VaultRequests)

	p4Ingress := make(chan Envelope, 20)
	p4Requests := make(chan AggregatedTokenRequest, 20)
	go P4_AggregationPlace(p4Ingress, p4Requests, 2)

	pLossIngress := make(chan ErrorToken, 20)
	pLossRequests := make(chan ErrorRequest, 20)
	go P_Loss_LossPlace(pLossIngress, pLossRequests)

	pGradIngress := make(chan GradientToken, 20)
	pGradRequests := make(chan GradientRequest, 20)
	go P_Grad_GradientPlace(pGradIngress, pGradRequests, 2)

	var wg sync.WaitGroup
	wg.Add(2)
	wg.Add(4)
	wg.Add(2)
	wg.Add(1)
	wg.Add(2)
	wg.Add(4)

	// Phase 5: T2 now receives *DataPlace[KanBatch] instead of chan RawTokenRequest.
	// It fans each batch out into individual concrete Envelopes for S2, preserving
	// all downstream scalar backpropagation semantics unchanged.
	go T2_StamperTransition(p1Place, s2Ingress, &wg)
	go T3_SplitterTransition(s2Requests, s3Ingresses, s10Ingress, totalRows, &wg)

	if mode == "lut" {
		t4_00 := NewLutForwardEdgeTransition(0, 0, "T4_00")
		t4_01 := NewLutForwardEdgeTransition(0, 1, "T4_01")
		t4_10 := NewLutForwardEdgeTransition(1, 0, "T4_10")
		t4_11 := NewLutForwardEdgeTransition(1, 1, "T4_11")

		t5_00 := NewLutForwardEdgeTransition(0, 0, "T5_00")
		t5_10 := NewLutForwardEdgeTransition(1, 0, "T5_10")

		t7_20 := NewLutBackpropEdgeTransition(0, 0, "T7_20", edges[4].LearningRate)
		t7_21 := NewLutBackpropEdgeTransition(0, 1, "T7_21", edges[5].LearningRate)

		t7_00 := NewLutBackpropEdgeTransition(0, 0, "T7_00", edges[0].LearningRate)
		t7_01 := NewLutBackpropEdgeTransition(0, 1, "T7_01", edges[1].LearningRate)
		t7_10 := NewLutBackpropEdgeTransition(1, 0, "T7_10", edges[2].LearningRate)
		t7_11 := NewLutBackpropEdgeTransition(1, 1, "T7_11", edges[3].LearningRate)

		go t4_00.Run(s3_0_Requests, pw00Reads, pH0Ingress, nil, totalRows, &wg)
		go t4_01.Run(s3_0_Requests, pw01Reads, pH1Ingress, nil, totalRows, &wg)
		go t4_10.Run(s3_1_Requests, pw10Reads, pH0Ingress, nil, totalRows, &wg)
		go t4_11.Run(s3_1_Requests, pw11Reads, pH1Ingress, nil, totalRows, &wg)

		go t5_00.Run(pH0Requests, pw20Reads, p4Ingress, pH0VaultIngress, totalRows, &wg)
		go t5_10.Run(pH1Requests, pw21Reads, p4Ingress, pH1VaultIngress, totalRows, &wg)

		go t7_20.Run(pLossRequests, nil, pH0VaultRequests, pw20Reads, pw20Updates, pGradIngress, totalRows, &wg)
		go t7_21.Run(pLossRequests, nil, pH1VaultRequests, pw21Reads, pw21Updates, pGradIngress, totalRows, &wg)

		go t7_00.Run(nil, pGradRequests, s10Requests, pw00Reads, pw00Updates, nil, totalRows, &wg)
		go t7_01.Run(nil, pGradRequests, s10Requests, pw01Reads, pw01Updates, nil, totalRows, &wg)
		go t7_10.Run(nil, pGradRequests, s10Requests, pw10Reads, pw10Updates, nil, totalRows, &wg)
		go t7_11.Run(nil, pGradRequests, s10Requests, pw11Reads, pw11Updates, nil, totalRows, &wg)
	} else {
		t4_00 := NewForwardEdgeTransition(0, 0, "T4_00")
		t4_01 := NewForwardEdgeTransition(0, 1, "T4_01")
		t4_10 := NewForwardEdgeTransition(1, 0, "T4_10")
		t4_11 := NewForwardEdgeTransition(1, 1, "T4_11")

		t5_00 := NewForwardEdgeTransition(0, 0, "T5_00")
		t5_10 := NewForwardEdgeTransition(1, 0, "T5_10")

		t7_20 := NewBackpropEdgeTransition(0, 0, "T7_20", edges[4].LearningRate, edges[4].GridSize, edges[4].Order)
		t7_21 := NewBackpropEdgeTransition(0, 1, "T7_21", edges[5].LearningRate, edges[5].GridSize, edges[5].Order)

		t7_00 := NewBackpropEdgeTransition(0, 0, "T7_00", edges[0].LearningRate, edges[0].GridSize, edges[0].Order)
		t7_01 := NewBackpropEdgeTransition(0, 1, "T7_01", edges[1].LearningRate, edges[1].GridSize, edges[1].Order)
		t7_10 := NewBackpropEdgeTransition(1, 0, "T7_10", edges[2].LearningRate, edges[2].GridSize, edges[2].Order)
		t7_11 := NewBackpropEdgeTransition(1, 1, "T7_11", edges[3].LearningRate, edges[3].GridSize, edges[3].Order)

		go t4_00.Run(s3_0_Requests, pw00Reads, pH0Ingress, nil, totalRows, &wg)
		go t4_01.Run(s3_0_Requests, pw01Reads, pH1Ingress, nil, totalRows, &wg)
		go t4_10.Run(s3_1_Requests, pw10Reads, pH0Ingress, nil, totalRows, &wg)
		go t4_11.Run(s3_1_Requests, pw11Reads, pH1Ingress, nil, totalRows, &wg)

		go t5_00.Run(pH0Requests, pw20Reads, p4Ingress, pH0VaultIngress, totalRows, &wg)
		go t5_10.Run(pH1Requests, pw21Reads, p4Ingress, pH1VaultIngress, totalRows, &wg)

		go t7_20.Run(pLossRequests, nil, pH0VaultRequests, pw20Reads, pw20Updates, pGradIngress, totalRows, &wg)
		go t7_21.Run(pLossRequests, nil, pH1VaultRequests, pw21Reads, pw21Updates, pGradIngress, totalRows, &wg)

		go t7_00.Run(nil, pGradRequests, s10Requests, pw00Reads, pw00Updates, nil, totalRows, &wg)
		go t7_01.Run(nil, pGradRequests, s10Requests, pw01Reads, pw01Updates, nil, totalRows, &wg)
		go t7_10.Run(nil, pGradRequests, s10Requests, pw10Reads, pw10Updates, nil, totalRows, &wg)
		go t7_11.Run(nil, pGradRequests, s10Requests, pw11Reads, pw11Updates, nil, totalRows, &wg)
	}

	go T5_SumTransition(p4Requests, pLossIngress, totalRows, &wg)

	wg.Wait()

	// s1Requests no longer exists — P1 is now a *DataPlace[KanBatch] whose
	// Queue channel was already closed after T1 finished loading. No close needed.
	close(s2Requests)
	close(s3_0_Requests)
	close(s3_1_Requests)
	close(s10Requests)
	close(pH0Requests)
	close(pH1Requests)
	close(pH0VaultRequests)
	close(pH1VaultRequests)
	close(p4Requests)
	close(pLossRequests)
	close(pGradRequests)

	close(s2Ingress)
	close(s3_0_Ingress)
	close(s3_1_Ingress)
	close(s10Ingress)
	close(pH0Ingress)
	close(pH1Ingress)
	close(pH0VaultIngress)
	close(pH1VaultIngress)
	close(p4Ingress)
	close(pLossIngress)
	close(pGradIngress)
	time.Sleep(50 * time.Millisecond)

	return nil
}

type edgeLutWeightsExport struct {
	MinX    float64   `json:"min_x"`
	MaxX    float64   `json:"max_x"`
	LUT     []float64 `json:"lut"`
}

type finalLutWeightsExport struct {
	NumBins int                             `json:"num_bins"`
	Edges   map[string]edgeLutWeightsExport `json:"edges"`
}

func writeFinalLutWeightsJSON(path string, l00, l01, l10, l11, l20, l21 *LutWeights) error {
	exportEdge := func(lw *LutWeights) edgeLutWeightsExport {
		multiplier := float64(int(1 << lw.ScaleShift))
		minX := float64(lw.MinX) / multiplier
		maxX := float64(lw.MaxX) / multiplier
		
		lut := make([]float64, len(lw.LUT))
		for i, val := range lw.LUT {
			lut[i] = float64(val) / multiplier
		}
		
		return edgeLutWeightsExport{
			MinX: minX,
			MaxX: maxX,
			LUT:  lut,
		}
	}

	payload := finalLutWeightsExport{
		NumBins: int(l00.NumBins),
		Edges: map[string]edgeLutWeightsExport{
			"l00": exportEdge(l00),
			"l01": exportEdge(l01),
			"l10": exportEdge(l10),
			"l11": exportEdge(l11),
			"l20": exportEdge(l20),
			"l21": exportEdge(l21),
		},
	}

	fmt.Printf("\n[Weights Export]\n")
	fmt.Printf("  Layer 1: %d edges, bins=%d\n", 4, l00.NumBins)
	
	m20 := float64(int(1 << l20.ScaleShift))
	fmt.Printf("  Layer 2: %d edges, domain=[%.4f, %.4f]\n", 2, float64(l20.MinX)/m20, float64(l20.MaxX)/m20)
	fmt.Printf("  Results written to: %s\n", path)

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(payload)
}

func writeLutPredictionsCSV(
	path string,
	rows []csvRow,
	l00, l01, l10, l11, l20, l21 *LutWeights,
) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("failed to create predictions file: %w", err)
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	if err := writer.Write([]string{"x0", "x1", "y_actual", "y_predicted"}); err != nil {
		return fmt.Errorf("failed to write predictions CSV header: %w", err)
	}

	for _, row := range rows {
		m00 := float64(int(1 << l00.ScaleShift))
		m10 := float64(int(1 << l10.ScaleShift))
		m01 := float64(int(1 << l01.ScaleShift))
		m11 := float64(int(1 << l11.ScaleShift))
		m20 := float64(int(1 << l20.ScaleShift))
		m21 := float64(int(1 << l21.ScaleShift))

		// Scale float64 inputs to quantized int32 space
		x0_00 := int32(math.Round(row.X[0] * m00))
		x1_10 := int32(math.Round(row.X[1] * m10))
		x0_01 := int32(math.Round(row.X[0] * m01))
		x1_11 := int32(math.Round(row.X[1] * m11))

		// Resolve Layer 1 lookup values
		phi00 := l00.LUT[GetLutIndex(x0_00, l00.MinX, l00.MaxX, l00.NumBins)]
		phi10 := l10.LUT[GetLutIndex(x1_10, l10.MinX, l10.MaxX, l10.NumBins)]
		h0 := (float64(phi00) / m00) + (float64(phi10) / m10)

		phi01 := l01.LUT[GetLutIndex(x0_01, l01.MinX, l01.MaxX, l01.NumBins)]
		phi11 := l11.LUT[GetLutIndex(x1_11, l11.MinX, l11.MaxX, l11.NumBins)]
		h1 := (float64(phi01) / m01) + (float64(phi11) / m11)

		// Scale Layer 1 sums to next layer's scale
		h0_20 := int32(math.Round(h0 * m20))
		h1_21 := int32(math.Round(h1 * m21))

		// Resolve Layer 2 prediction
		phi20 := l20.LUT[GetLutIndex(h0_20, l20.MinX, l20.MaxX, l20.NumBins)]
		phi21 := l21.LUT[GetLutIndex(h1_21, l21.MinX, l21.MaxX, l21.NumBins)]
		pred := (float64(phi20) / m20) + (float64(phi21) / m21)

		record := []string{
			fmt.Sprintf("%.6f", row.X[0]),
			fmt.Sprintf("%.6f", row.X[1]),
			fmt.Sprintf("%.6f", row.Y),
			fmt.Sprintf("%.6f", pred),
		}

		if err := writer.Write(record); err != nil {
			return fmt.Errorf("failed to write predictions CSV row: %w", err)
		}
	}

	writer.Flush()
	return writer.Error()
}
func readWeightSnapshot(reads chan<- WeightReadRequest) *SplineWeights {
	inbox := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox}
	return <-inbox
}

// readLutSnapshot requests the current LutWeights state from a weight place goroutine.
// It sends a WeightReadRequest with a non-nil ReplyToLut channel so the place actor
// knows to return a LUT snapshot rather than B-spline weights.
func readLutSnapshot(reads chan<- WeightReadRequest) *LutWeights {
	inbox := make(chan *LutWeights, 1)
	reads <- WeightReadRequest{ReplyToLut: inbox}
	return <-inbox
}

// computeMSELut evaluates the fixed 2-2-1 KAN network using discrete LUT bin lookups
// instead of continuous B-spline evaluation.
// Network topology: h0 = phi_00(x0) + phi_10(x1), h1 = phi_01(x0) + phi_11(x1)
//                  out = phi_20(h0) + phi_21(h1)
func computeMSELut(rows []csvRow, l00, l01, l10, l11, l20, l21 *LutWeights) float64 {
	if len(rows) == 0 {
		return 0
	}
	sum := 0.0
	for _, row := range rows {
		m00 := float64(int(1 << l00.ScaleShift))
		m10 := float64(int(1 << l10.ScaleShift))
		m01 := float64(int(1 << l01.ScaleShift))
		m11 := float64(int(1 << l11.ScaleShift))
		m20 := float64(int(1 << l20.ScaleShift))
		m21 := float64(int(1 << l21.ScaleShift))

		// Scale float64 inputs to quantized int32 space
		x0_00 := int32(math.Round(row.X[0] * m00))
		x1_10 := int32(math.Round(row.X[1] * m10))
		x0_01 := int32(math.Round(row.X[0] * m01))
		x1_11 := int32(math.Round(row.X[1] * m11))

		// Resolve Layer 1 lookup values
		phi00 := l00.LUT[GetLutIndex(x0_00, l00.MinX, l00.MaxX, l00.NumBins)]
		phi10 := l10.LUT[GetLutIndex(x1_10, l10.MinX, l10.MaxX, l10.NumBins)]
		h0 := (float64(phi00) / m00) + (float64(phi10) / m10)

		phi01 := l01.LUT[GetLutIndex(x0_01, l01.MinX, l01.MaxX, l01.NumBins)]
		phi11 := l11.LUT[GetLutIndex(x1_11, l11.MinX, l11.MaxX, l11.NumBins)]
		h1 := (float64(phi01) / m01) + (float64(phi11) / m11)

		// Scale Layer 1 sums to next layer's scale
		h0_20 := int32(math.Round(h0 * m20))
		h1_21 := int32(math.Round(h1 * m21))

		// Resolve Layer 2 prediction
		phi20 := l20.LUT[GetLutIndex(h0_20, l20.MinX, l20.MaxX, l20.NumBins)]
		phi21 := l21.LUT[GetLutIndex(h1_21, l21.MinX, l21.MaxX, l21.NumBins)]
		pred := (float64(phi20) / m20) + (float64(phi21) / m21)

		diff := row.Y - pred
		sum += diff * diff
	}
	return sum / float64(len(rows))
}

type edgeWeightsExport struct {
	Grid    []float64 `json:"grid"`
	Weights []float64 `json:"weights"`
}

type finalWeightsExport struct {
	GridSize int                          `json:"grid_size"`
	Order    int                          `json:"order"`
	Edges    map[string]edgeWeightsExport `json:"edges"`
}

type trainingConfigExport struct {
	Blueprint struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		Version     string `json:"version"`
	} `json:"blueprint"`
	Prefix          string  `json:"prefix"`
	Dataset         string  `json:"dataset"`
	TestDataset     string  `json:"test_dataset"`
	TotalRows       int     `json:"total_rows"`
	InitialGridSize int     `json:"initial_grid_size"`
	FinalGridSize   int     `json:"final_grid_size"`
	Order           int     `json:"order"`
	LearningRate    float64 `json:"learning_rate"`
	MaxCycles       int     `json:"max_cycles"`
	MinCycles       int     `json:"min_cycles"`
	ConvergenceEps  float64 `json:"convergence_eps"`
	MaxGridSize     int     `json:"max_grid_size"`
	MinGridSize     int     `json:"min_grid_size"`
	LRScaleOnExtend float64 `json:"lr_scale_on_extend"`
	ReduceThreshold float64 `json:"reduce_threshold"`
	GridCooldown    int     `json:"grid_cooldown_cycles"`
	TotalCycles     int     `json:"total_cycles"`
	Converged       bool    `json:"converged"`
}

func writeResultsOutputs(
	cfg *Config,
	prefix string,
	dataset string,
	testDataset string,
	rows []csvRow,
	testRows []csvRow,
	totalRows int,
	initialGridSize int,
	finalGridSize int,
	actualCycles int,
	converged bool,
	trainMSEHistory []float64,
	testMSEHistory []float64,
	gridSizeHistory []int,
	gridEventHistory []string,
	hasTest bool,
	learningRate float64,
	pw00Reads chan WeightReadRequest,
	pw01Reads chan WeightReadRequest,
	pw10Reads chan WeightReadRequest,
	pw11Reads chan WeightReadRequest,
	pw20Reads chan WeightReadRequest,
	pw21Reads chan WeightReadRequest,
) {
	resultsDir := cfg.Output.ResultsDir
	if err := os.MkdirAll(resultsDir, 0755); err != nil {
		fmt.Printf("[Warning] could not create results directory: %v\n", err)
		return
	}

	// Educational Comment for Beginner Go Programmers:
	// We query the final weight snapshots from each edge actor (P_W place goroutine) once here.
	// This reduces overhead from repeated channel requests and ensures all export formats
	// share the exact same snapshot, even as background state transitions complete.
	var w00, w01, w10, w11, w20, w21 *SplineWeights
	var l00, l01, l10, l11, l20, l21 *LutWeights
	
	if cfg.Blueprint.Mode == "lut" {
		l00 = readLutSnapshot(pw00Reads)
		l01 = readLutSnapshot(pw01Reads)
		l10 = readLutSnapshot(pw10Reads)
		l11 = readLutSnapshot(pw11Reads)
		l20 = readLutSnapshot(pw20Reads)
		l21 = readLutSnapshot(pw21Reads)
	} else {
		w00 = readWeightSnapshot(pw00Reads)
		w01 = readWeightSnapshot(pw01Reads)
		w10 = readWeightSnapshot(pw10Reads)
		w11 = readWeightSnapshot(pw11Reads)
		w20 = readWeightSnapshot(pw20Reads)
		w21 = readWeightSnapshot(pw21Reads)
	}

	if cfg.Output.SaveHistory {
		mseCSVPath := resultPath(resultsDir, prefix, "mse_history.csv")
		if err := writeMSEHistoryCSV(mseCSVPath, trainMSEHistory, testMSEHistory, gridSizeHistory, gridEventHistory, actualCycles, hasTest); err != nil {
			fmt.Printf("[Warning] could not write %s: %v\n", mseCSVPath, err)
		}
	}

	if cfg.Output.SaveWeights {
		finalWeightsPath := resultPath(resultsDir, prefix, "final_weights.json")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeFinalLutWeightsJSON(finalWeightsPath, l00, l01, l10, l11, l20, l21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
			}
		} else {
			if err := writeFinalWeightsJSON(finalWeightsPath, finalGridSize, cfg.Splines.Order, w00, w01, w10, w11, w20, w21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
			}
		}
	}

	if cfg.Output.SaveTest && hasTest && len(testRows) > 0 {
		testPredPath := resultPath(resultsDir, prefix, "test_predictions.csv")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeLutPredictionsCSV(testPredPath, testRows, l00, l01, l10, l11, l20, l21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", testPredPath, err)
			}
		} else {
			if err := writePredictionsCSV(testPredPath, testRows, w00, w01, w10, w11, w20, w21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", testPredPath, err)
			}
		}
	}

	if cfg.Output.SaveTrain && len(rows) > 0 {
		trainPredPath := resultPath(resultsDir, prefix, "train_predictions.csv")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeLutPredictionsCSV(trainPredPath, rows, l00, l01, l10, l11, l20, l21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", trainPredPath, err)
			}
		} else {
			if err := writePredictionsCSV(trainPredPath, rows, w00, w01, w10, w11, w20, w21); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", trainPredPath, err)
			}
		}
	}

	trainingConfigPath := resultPath(resultsDir, prefix, "training_config.json")
	config := trainingConfigExport{
		Prefix:          prefix,
		Dataset:         dataset,
		TestDataset:     testDataset,
		TotalRows:       totalRows,
		InitialGridSize: initialGridSize,
		FinalGridSize:   finalGridSize,
		Order:           cfg.Splines.Order,
		LearningRate:    learningRate,
		MaxCycles:       cfg.Training.MaxCycles,
		MinCycles:       cfg.Training.MinCycles,
		ConvergenceEps:  cfg.Training.ConvergenceEps,
		MaxGridSize:     cfg.Splines.MaxGridSize,
		MinGridSize:     cfg.Splines.MinGridSize,
		LRScaleOnExtend: cfg.Splines.LRScaleOnExtend,
		ReduceThreshold: cfg.Splines.ReduceThreshold,
		GridCooldown:    cfg.Splines.GridCooldown,
		TotalCycles:     actualCycles,
		Converged:       converged,
	}
	config.Blueprint.Name = cfg.Blueprint.Name
	config.Blueprint.Description = cfg.Blueprint.Description
	config.Blueprint.Version = cfg.Blueprint.Version
	if err := writeTrainingConfigJSON(trainingConfigPath, config); err != nil {
		fmt.Printf("[Warning] could not write %s: %v\n", trainingConfigPath, err)
	}
}

func writeMSEHistoryCSV(path string, trainMSEHistory, testMSEHistory []float64, gridSizeHistory []int, gridEventHistory []string, actualCycles int, hasTest bool) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	if err := writer.Write([]string{"cycle", "train_mse", "test_mse", "grid_size", "grid_event"}); err != nil {
		return err
	}

	for cycle := 0; cycle <= actualCycles; cycle++ {
		testMSE := ""
		if hasTest {
			testMSE = fmt.Sprintf("%.6f", testMSEHistory[cycle])
		}
		row := []string{
			strconv.Itoa(cycle),
			fmt.Sprintf("%.6f", trainMSEHistory[cycle]),
			testMSE,
			strconv.Itoa(gridSizeHistory[cycle]),
			gridEventHistory[cycle],
		}
		if err := writer.Write(row); err != nil {
			return err
		}
	}

	writer.Flush()
	return writer.Error()
}

func writeFinalWeightsJSON(path string, finalGrid int, splineOrder int, w00, w01, w10, w11, w20, w21 *SplineWeights) error {
	payload := finalWeightsExport{
		GridSize: finalGrid,
		Order:    splineOrder,
		Edges: map[string]edgeWeightsExport{
			"w00": {Grid: append([]float64{}, w00.Grid...), Weights: append([]float64{}, w00.Weights...)},
			"w01": {Grid: append([]float64{}, w01.Grid...), Weights: append([]float64{}, w01.Weights...)},
			"w10": {Grid: append([]float64{}, w10.Grid...), Weights: append([]float64{}, w10.Weights...)},
			"w11": {Grid: append([]float64{}, w11.Grid...), Weights: append([]float64{}, w11.Weights...)},
			"w20": {Grid: append([]float64{}, w20.Grid...), Weights: append([]float64{}, w20.Weights...)},
			"w21": {Grid: append([]float64{}, w21.Grid...), Weights: append([]float64{}, w21.Weights...)},
		},
	}

	// Educational Comment for Beginner Go Programmers:
	// Here we print a formatted, structured summary of the weight export to the console.
	// fmt.Printf allows us to format a string using verbs like:
	// - %d for printing integers (e.g. number of edges, grid size, order)
	// - %.4f for printing float64 numbers with exactly 4 decimal places (e.g. domain boundaries)
	// - %s for printing strings (e.g. file path)
	// This helps developers visually inspect the model configuration directly on screen.
	fmt.Printf("\n[Weights Export]\n")
	fmt.Printf("  Layer 1: %d edges, grid=%d, order=%d\n", 4, finalGrid, splineOrder)
	fmt.Printf("  Layer 2: %d edges, domain=[%.4f, %.4f]\n", 2, w20.MinX, w20.MaxX)
	fmt.Printf("  Results written to: %s\n", path)

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(payload)
}

// writePredictionsCSV evaluates the final 2-2-1 KAN model predictions for the provided dataset rows
// and writes them into a CSV file.
//
// Educational Comment for Beginner Go Programmers:
// - Pointers (*SplineWeights) are passed to avoid copying structure data, improving execution speed.
// - CSV writing in Go uses the standard "encoding/csv" package. We call Flush() at the end to make sure
//   all written lines are flushed from memory buffers to the physical file on disk.
func writePredictionsCSV(
	path string,
	rows []csvRow,
	w00, w01, w10, w11, w20, w21 *SplineWeights,
) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("failed to create predictions file: %w", err)
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	if err := writer.Write([]string{"x0", "x1", "y_actual", "y_predicted"}); err != nil {
		return fmt.Errorf("failed to write predictions CSV header: %w", err)
	}

	for _, row := range rows {
		// Layer 1 hidden node activations
		h0 := EvaluateSpline(row.X[0], w00.Weights, w00.Grid, w00.Order) +
			EvaluateSpline(row.X[1], w10.Weights, w10.Grid, w10.Order)
		h1 := EvaluateSpline(row.X[0], w01.Weights, w01.Grid, w01.Order) +
			EvaluateSpline(row.X[1], w11.Weights, w11.Grid, w11.Order)

		// Layer 2 output node prediction
		pred := EvaluateSpline(h0, w20.Weights, w20.Grid, w20.Order) +
			EvaluateSpline(h1, w21.Weights, w21.Grid, w21.Order)

		record := []string{
			fmt.Sprintf("%.6f", row.X[0]),
			fmt.Sprintf("%.6f", row.X[1]),
			fmt.Sprintf("%.6f", row.Y),
			fmt.Sprintf("%.6f", pred),
		}

		if err := writer.Write(record); err != nil {
			return fmt.Errorf("failed to write predictions CSV row: %w", err)
		}
	}

	writer.Flush()
	return writer.Error()
}

func writeTrainingConfigJSON(path string, config trainingConfigExport) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(config)
}

// csvRow holds one parsed row from the dataset.
type csvRow struct {
	X []float64
	Y float64
}

// estimateHiddenRange estimates the hidden-layer input domain used by layer-2 edges.
// With identity initialisation on layer-1, h0 and h1 are approximately x0 + x1.
func estimateHiddenRange(rows []csvRow) (h0Min, h0Max, h1Min, h1Max float64) {
	h0Min, h1Min = math.MaxFloat64, math.MaxFloat64
	h0Max, h1Max = -math.MaxFloat64, -math.MaxFloat64

	for _, row := range rows {
		h0 := row.X[0] + row.X[1]
		h1 := row.X[0] + row.X[1]

		if h0 < h0Min {
			h0Min = h0
		}
		if h0 > h0Max {
			h0Max = h0
		}
		if h1 < h1Min {
			h1Min = h1
		}
		if h1 > h1Max {
			h1Max = h1
		}
	}

	if len(rows) == 0 {
		return 0.0, 1.0, 0.0, 1.0
	}

	return
}

type hiddenDomainDiagnostics struct {
	h0Min      float64
	h0Max      float64
	h1Min      float64
	h1Max      float64
	h0DomainLo float64
	h0DomainHi float64
	h1DomainLo float64
	h1DomainHi float64
	h0OutPct   float64
	h1OutPct   float64
}

func collectHiddenDomainDiagnostics(rows []csvRow, w00, w01, w10, w11, w20, w21 *SplineWeights) hiddenDomainDiagnostics {
	d := hiddenDomainDiagnostics{}
	if len(rows) == 0 {
		return d
	}

	d.h0Min, d.h1Min = math.MaxFloat64, math.MaxFloat64
	d.h0Max, d.h1Max = -math.MaxFloat64, -math.MaxFloat64
	d.h0DomainLo = w20.Grid[w20.Order]
	d.h0DomainHi = w20.Grid[len(w20.Grid)-w20.Order-1]
	d.h1DomainLo = w21.Grid[w21.Order]
	d.h1DomainHi = w21.Grid[len(w21.Grid)-w21.Order-1]

	h0Out := 0
	h1Out := 0

	for _, row := range rows {
		h0 := EvaluateSpline(row.X[0], w00.Weights, w00.Grid, w00.Order) +
			EvaluateSpline(row.X[1], w10.Weights, w10.Grid, w10.Order)
		h1 := EvaluateSpline(row.X[0], w01.Weights, w01.Grid, w01.Order) +
			EvaluateSpline(row.X[1], w11.Weights, w11.Grid, w11.Order)

		if h0 < d.h0Min {
			d.h0Min = h0
		}
		if h0 > d.h0Max {
			d.h0Max = h0
		}
		if h1 < d.h1Min {
			d.h1Min = h1
		}
		if h1 > d.h1Max {
			d.h1Max = h1
		}

		if h0 < d.h0DomainLo || h0 > d.h0DomainHi {
			h0Out++
		}
		if h1 < d.h1DomainLo || h1 > d.h1DomainHi {
			h1Out++
		}
	}

	d.h0OutPct = 100 * float64(h0Out) / float64(len(rows))
	d.h1OutPct = 100 * float64(h1Out) / float64(len(rows))
	return d
}

// loadCSVRows reads the entire dataset into memory for verification.
func loadCSVRows(filename string) ([]csvRow, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to open %s: %w", filename, err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	var rows []csvRow

	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("failed reading %s: %w", filename, err)
		}
		if len(record) < 2 {
			continue
		}

		var xVals []float64
		for _, s := range record[:len(record)-1] {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid float %q: %w", s, err)
			}
			xVals = append(xVals, v)
		}

		y, err := strconv.ParseFloat(record[len(record)-1], 64)
		if err != nil {
			return nil, fmt.Errorf("invalid target %q: %w", record[len(record)-1], err)
		}

		rows = append(rows, csvRow{X: xVals, Y: y})
	}

	return rows, nil
}

// computeMSE evaluates the fixed 2-2-1 two-layer KAN:
// h0 = phi_00(x0) + phi_10(x1)
// h1 = phi_01(x0) + phi_11(x1)
// out = phi_20(h0) + phi_21(h1)
func computeMSE(rows []csvRow, w00, w01, w10, w11, w20, w21 *SplineWeights) float64 {
	if len(rows) == 0 {
		return 0
	}
	sum := 0.0
	for _, row := range rows {
		h0 := EvaluateSpline(row.X[0], w00.Weights, w00.Grid, w00.Order) +
			EvaluateSpline(row.X[1], w10.Weights, w10.Grid, w10.Order)
		h1 := EvaluateSpline(row.X[0], w01.Weights, w01.Grid, w01.Order) +
			EvaluateSpline(row.X[1], w11.Weights, w11.Grid, w11.Order)

		pred := EvaluateSpline(h0, w20.Weights, w20.Grid, w20.Order) +
			EvaluateSpline(h1, w21.Weights, w21.Grid, w21.Order)

		diff := row.Y - pred
		sum += diff * diff
	}
	return sum / float64(len(rows))
}

// countCSVRows counts data rows in a CSV file so worker loops know
// exactly how many samples T1 will ingest.
func countCSVRows(filename string) (int, error) {
	file, err := os.Open(filename)
	if err != nil {
		return 0, fmt.Errorf("failed to open dataset %s: %w", filename, err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	count := 0
	for {
		_, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return 0, fmt.Errorf("failed reading dataset %s: %w", filename, err)
		}
		count++
	}
	return count, nil
}

// abs returns the absolute value of x.
