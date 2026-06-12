package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"strconv"
	"sync"
	"time"

	"gopkg.in/yaml.v3"
)

// Constants for configuring the channel capacities across the CPN engine.
const (
	// DataChannelBufferSize is the capacity for channels carrying high-volume token data.
	DataChannelBufferSize = 20 // Increased from 20

	// ControlChannelBufferSize is the capacity for channels carrying low-volume control signals.
	ControlChannelBufferSize = 1 // Keep this at 1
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
	// Display the weight initialisation strategy. If a non-zero seed is set, show it so
	// the user knows this run is reproducible. 0 means "seeded from the clock" (random).
	if cfg.Blueprint.InitSeed != 0 {
		fmt.Printf("║  Init        : strategy=%s  seed=%d\n",
			cfg.Blueprint.InitStrategy, cfg.Blueprint.InitSeed)
	} else {
		fmt.Printf("║  Init        : strategy=%s  seed=<random>\n",
			cfg.Blueprint.InitStrategy)
	}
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

func printResolvedEdgeConfigs(cfg *Config, edges []ResolvedEdgeConfig) {
	if cfg.Blueprint.Mode == "lut" {
		// In LUT mode, GridSize and Order are B-spline concepts that don't apply.
		// The meaningful capacity parameter is LutBins — the number of discrete memory slots.
		fmt.Println("[Edge Config]  EdgeID   LutBins  LR        InitStrategy")
		fmt.Println("[Edge Config]  ------   -------  ----------  -------------")
		for _, e := range edges {
			marker := ""
			if isOverridden(cfg, e.EdgeID) {
				marker = " *"
			}
			fmt.Printf("[Edge Config]  %-6s   %-7d  %.6f  %-13s%s\n",
				e.EdgeID, e.LutBins, e.LearningRate, e.InitStrategy, marker)
		}
	} else {
		fmt.Println("[Edge Config]  EdgeID   GridSize  Order  MaxGrid  LR        InitStrategy")
		fmt.Println("[Edge Config]  ------   --------  -----  -------  ----------  -------------")
		for _, e := range edges {
			marker := ""
			if isOverridden(cfg, e.EdgeID) {
				marker = " *"
			}
			fmt.Printf("[Edge Config]  %-6s   %-8d  %-5d  %-7d  %.6f  %-13s%s\n",
				e.EdgeID, e.GridSize, e.Order, e.MaxGridSize, e.LearningRate, e.InitStrategy, marker)
		}
	}
	fmt.Println("[Edge Config]  * = overridden from default")
}

// extendAllWeights applies per-edge grid extension respecting each edge's
// own MaxGridSize. Edges already at max are skipped.
func extendAllWeights(
	edges []ResolvedEdgeConfig,
	lrScale float64,
	extends []chan GridExtendRequest,
) (updated []ResolvedEdgeConfig, anyExtended bool) {
	updated = make([]ResolvedEdgeConfig, len(edges))
	copy(updated, edges)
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
	edges []ResolvedEdgeConfig,
	lrScaleOnExtend float64,
	reduces []chan GridReduceRequest,
) (updated []ResolvedEdgeConfig, anyReduced bool) {
	updated = make([]ResolvedEdgeConfig, len(edges))
	copy(updated, edges)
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

func anyEdgeCanExtend(edges []ResolvedEdgeConfig) bool {
	for _, e := range edges {
		if e.GridSize < e.MaxGridSize {
			return true
		}
	}
	return false
}

func anyEdgeCanReduce(edges []ResolvedEdgeConfig) bool {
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
	configFlag := flag.String("config", "", "path to YAML config file (required)")
	cpuProfileFlag := flag.String("cpuprofile", "", "write CPU profile to file")
	memProfileFlag := flag.String("memprofile", "", "write memory profile to file")
	// Add these two:
	goroProfileFlag := flag.String("goroutineprofile", "", "write goroutine profile to file")
	blockProfileFlag := flag.String("blockprofile", "", "write block profile to file")

	flag.Parse()

	if *configFlag == "" {
		fmt.Fprintln(os.Stderr, "Error: --config flag is required")
		flag.Usage()
		os.Exit(1)
	}

	// 1. Block Profiling must be enabled BEFORE your application logic runs
	if *blockProfileFlag != "" {
		// Set rate to 1 to capture every block event (or 100000 for a sample rate)
		runtime.SetBlockProfileRate(1)

		// Set up a defer block to write the file right before the program exits
		defer func() {
			f, err := os.Create(*blockProfileFlag)
			if err != nil {
				fmt.Printf("could not create block profile: %v\n", err)
				os.Exit(1)
			}
			defer func() {
				_ = f.Close()
			}()

			if p := pprof.Lookup("block"); p != nil {
				_ = p.WriteTo(f, 0)
			}
		}()
	}

	// 2. Goroutine Profiling snapshot on exit
	if *goroProfileFlag != "" {
		defer func() {
			f, err := os.Create(*goroProfileFlag)
			if err != nil {
				fmt.Printf("could not create goroutine profile: %v\n", err)
				os.Exit(1)
			}
			defer func() {
				_ = f.Close()
			}()

			if p := pprof.Lookup("goroutine"); p != nil {
				_ = p.WriteTo(f, 0)
			}
		}()
	}

	if *cpuProfileFlag != "" {
		f, err := os.Create(*cpuProfileFlag)
		if err != nil {
			fmt.Printf("could not create CPU profile: %v\n", err)
			os.Exit(1)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			fmt.Printf("could not start CPU profile: %v\n", err)
		}
		defer pprof.StopCPUProfile()
	}

	if *memProfileFlag != "" {
		defer func() {
			f, err := os.Create(*memProfileFlag)
			if err != nil {
				fmt.Printf("could not create memory profile: %v\n", err)
				return
			}
			defer func() {
				_ = f.Close()
			}()
			runtime.GC() // get up-to-date statistics
			if err := pprof.WriteHeapProfile(f); err != nil {
				fmt.Printf("could not write memory profile: %v\n", err)
			}
		}()
	}

	if *configFlag == "" {
		fmt.Println("Error: -config flag is required. Please specify a path to a YAML config file.")
		flag.Usage()
		os.Exit(1)
	}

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

	// Educational Comment for Beginner Go Programmers:
	// Instead of hardcoding L1 and L2 edge configuration resolves, we dynamically query and resolve
	// all edges connecting layers L and L+1 programmatically. We store the resolved configurations
	// in a slice (`edgeStates`) and a map (`edgeMap`) for downstream lookup.
	var edgeStates []ResolvedEdgeConfig
	edgeMap := make(map[string]ResolvedEdgeConfig)
	for l := 0; l < len(cfg.Network.Layers)-1; l++ {
		inDim := cfg.Network.Layers[l]
		outDim := cfg.Network.Layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				edgeConf := ResolveEdge(cfg, edgeID)
				edgeStates = append(edgeStates, edgeConf)
				edgeMap[edgeID] = edgeConf
			}
		}
	}
	printResolvedEdgeConfigs(cfg, edgeStates)

	// Preserve representative values for logging/output compatibility.
	// Runtime behavior uses edgeStates directly.
	currentGridSize := edgeStates[0].GridSize
	currentLearningRate := edgeStates[0].LearningRate
	initialGridSize := currentGridSize

	dataFilename := cfg.Data.Train
	totalRows := 0
	var rows []csvRow
	var testRows []csvRow

	if cfg.Data.SourceTransition == "T1_LoadFormulaeTransition" {
		rows, err = generateFormulaRows(cfg.Data)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
		totalRows = len(rows)
		dataFilename = fmt.Sprintf("formulae:%s", cfg.Blueprint.Name)
	} else {
		totalRows, err = countCSVRows(dataFilename)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
		if totalRows == 0 {
			fmt.Printf("Engine Failed: dataset %s contains no rows\n", dataFilename)
			return
		}

		rows, err = loadCSVRows(dataFilename)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}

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
	}

	fmt.Printf("Dataset: %s (%d rows)\n", dataFilename, totalRows)

	// Educational Comment for Beginner Go Programmers:
	// On network boot, we recursively estimate the feature activation domains for all node layers.
	// This replaces hardcoded domain bounds and allows proper B-spline support on arbitrary shapes.
	domains := estimateNodeDomains(rows, cfg.Network.Layers)

	// Educational Comment for Beginner Go Programmers:
	// We create a seeded random number generator (*rand.Rand) to drive the weight initialisation.
	// Using a shared generator (rather than calling rand.Float64() which uses a global, goroutine-
	// unsafe generator) makes the init sequence reproducible when a fixed seed is set.
	//
	// If the user sets init_seed to 0 (the default), we seed from the current nanosecond clock,
	// producing a different (non-deterministic) sequence every run.
	initSeed := cfg.Blueprint.InitSeed
	if initSeed == 0 {
		initSeed = time.Now().UnixNano()
	}
	initRng := rand.New(rand.NewPCG(uint64(initSeed), 0))

	initialW := make(map[string]*SplineWeights)
	initialLut := make(map[string]*LutWeights)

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
		// Route through the strategy-aware factory. The same shared RNG (initRng) is used
		// for every edge, so the sequence is fully reproducible for a given seed.
		return NewLutWeightsWithStrategy(bins, minX, maxX, 12, edge.InitStrategy, initRng)
	}

	for l := 0; l < len(cfg.Network.Layers)-1; l++ {
		inDim := cfg.Network.Layers[l]
		outDim := cfg.Network.Layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				edgeConf := edgeMap[edgeID]
				minX := domains[l][i].Min
				maxX := domains[l][i].Max

				// Apply a 10% domain padding/safety margin
				span := maxX - minX
				if span <= 0 {
					span = 1.0
				}
				margin := 0.10 * span
				minX = minX - margin
				maxX = maxX + margin

				// Educational Comment for Beginner Go Programmers:
				// NewSplineWeightsWithStrategy returns a struct value (SplineWeights).
				// We assign its address (&sw) to initialW[edgeID] because our map stores pointers (*SplineWeights)
				// to avoid copying struct fields when passing them around.
				// Go's compiler automatically does "escape analysis" here, promoting sw to the heap
				// so its pointer remains valid even after the loop iteration finishes.
				sw := NewSplineWeightsWithStrategy(edgeConf.GridSize, edgeConf.Order, minX, maxX, edgeConf.InitStrategy, initRng)
				initialW[edgeID] = &sw
				initialLut[edgeID] = buildLut(edgeConf, minX, maxX)
			}
		}
	}

	// Strategy 3: Orthogonal Init (Global Pass)
	// If the blueprint requested orthogonal initialisation, we perform a second pass
	// over the initialised weights to apply Gram-Schmidt orthogonalisation across
	// sibling edges (edges feeding into the same output node j).
	if cfg.Blueprint.InitStrategy == "orthogonal" {
		if cfg.Blueprint.Mode == "lut" {
			logf("[Warning] Orthogonal initialisation requested, but mode is 'lut'. Gram-Schmidt is lossy on int32 quantised vectors. Falling back to identity.\n")
		} else {
			for l := 0; l < len(cfg.Network.Layers)-1; l++ {
				inDim := cfg.Network.Layers[l]
				outDim := cfg.Network.Layers[l+1]
				for j := 0; j < outDim; j++ {
					// Collect sibling edges
					var siblings []*SplineWeights
					for i := 0; i < inDim; i++ {
						edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
						siblings = append(siblings, initialW[edgeID])
					}

					if len(siblings) > 1 {
						// Extract weight vectors
						var vecs [][]float64
						for _, sw := range siblings {
							vecs = append(vecs, sw.Weights)
						}

						// Orthogonalise
						orthoVecs := GramSchmidtOrthogonalize(vecs)

						// Write back
						for i, sw := range siblings {
							copy(sw.Weights, orthoVecs[i])
						}
					}
				}
			}
			logf("[Init] Applied Gram-Schmidt orthogonalisation to sibling edges.\n")
		}
	}

	logicalCPUs := runtime.NumCPU()
	cycleDurationHistory := make([]time.Duration, cfg.Training.MaxCycles+1)
	cycleGoroutineHistory := make([]int, cfg.Training.MaxCycles+1)
	cycleHeapAllocHistory := make([]uint64, cfg.Training.MaxCycles+1)
	cycleMemChurnHistory := make([]uint64, cfg.Training.MaxCycles+1)
	cycleHeapEndHistory := make([]uint64, cfg.Training.MaxCycles+1)
	cycleT1DurHistory := make([]float64, cfg.Training.MaxCycles+1)
	cycleFwdDurHistory := make([]float64, cfg.Training.MaxCycles+1)
	cycleBwdDurHistory := make([]float64, cfg.Training.MaxCycles+1)

	baselineStart := time.Now()
	trainMSEHistory := make([]float64, cfg.Training.MaxCycles+1)
	if cfg.Blueprint.Mode == "lut" {
		trainMSEHistory[0] = computeMSELut(rows, cfg.Network.Layers, initialLut)
	} else {
		trainMSEHistory[0] = computeMSE(rows, cfg.Network.Layers, initialW)
	}

	// Track which grid size was active at each cycle for clear logging.
	gridSizeHistory := make([]int, cfg.Training.MaxCycles+1)
	gridSizeHistory[0] = currentGridSize
	gridEventHistory := make([]string, cfg.Training.MaxCycles+1)
	gridEventHistory[0] = "init"

	var testMSEHistory []float64
	if testRows != nil {
		testMSEHistory = make([]float64, cfg.Training.MaxCycles+1)
		if cfg.Blueprint.Mode == "lut" {
			testMSEHistory[0] = computeMSELut(testRows, cfg.Network.Layers, initialLut)
		} else {
			testMSEHistory[0] = computeMSE(testRows, cfg.Network.Layers, initialW)
		}
	}
	cycleDurationHistory[0] = time.Since(baselineStart)

	fmt.Printf("\n--- Multi-Cycle Training: convergence detection enabled ---\n")
	if testRows != nil {
		fmt.Printf("[Cycle 0 | grid=%d] Train MSE: %.6f  Test MSE: %.6f (baseline) [duration: %s]\n", currentGridSize, trainMSEHistory[0], testMSEHistory[0], cycleDurationHistory[0])
	} else {
		fmt.Printf("[Cycle 0 | grid=%d] Initial MSE: %.6f (baseline) [duration: %s]\n", currentGridSize, trainMSEHistory[0], cycleDurationHistory[0])
	}

	// Educational Comment for Beginner Go Programmers:
	// We instantiate weight places and their read/update channels dynamically using maps keyed by edgeID.
	// Go maps are hash-table structures providing average O(1) read and write time complexities,
	// allowing clean, loop-based wiring inside our runtime cycles.
	pwReads := make(map[string]chan WeightReadRequest)
	pwUpdates := make(map[string]chan AveragedGradRequest)
	pwExtends := make(map[string]chan GridExtendRequest)
	pwReduces := make(map[string]chan GridReduceRequest)

	var extendChans []chan GridExtendRequest
	var reduceChans []chan GridReduceRequest

	edgeIdx := 0
	for l := 0; l < len(cfg.Network.Layers)-1; l++ {
		inDim := cfg.Network.Layers[l]
		outDim := cfg.Network.Layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)

				reads := make(chan WeightReadRequest, DataChannelBufferSize)
				updates := make(chan AveragedGradRequest, DataChannelBufferSize)
				extends := make(chan GridExtendRequest, ControlChannelBufferSize)
				reduces := make(chan GridReduceRequest, ControlChannelBufferSize)

				pwReads[edgeID] = reads
				pwUpdates[edgeID] = updates
				pwExtends[edgeID] = extends
				pwReduces[edgeID] = reduces

				extendChans = append(extendChans, extends)
				reduceChans = append(reduceChans, reduces)

				numBasis := len(initialW[edgeID].Weights)
				var optimizer Optimizer
				switch cfg.Training.Optimizer {
				case "kaczmarz":
					optimizer = NewBatchKaczmarzOptimizer(cfg.Training.LearningRate)
				case "adam":
					fallthrough
				default:
					optimizer = NewAdamOptimizer(numBasis, cfg.Training.LearningRate)
				}

				go PWSplineWeightPlace(edgeIdx, *initialW[edgeID], initialLut[edgeID], reads, updates, extends, reduces, optimizer)
				edgeIdx++
			}
		}
	}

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

	var peakGoroutines int
	var peakHeapAlloc uint64

	trainingStart := time.Now()
	for cycle := 1; cycle <= cfg.Training.MaxCycles; cycle++ {
		cycleStart := time.Now()
		var cycleMemStart runtime.MemStats
		runtime.ReadMemStats(&cycleMemStart)
		var cyclePeakGoroutines int
		var cyclePeakHeapAlloc uint64

		gridEventHistory[cycle] = "none"
		canGridAdapt := (cycle - lastGridEventCycle) >= cfg.Splines.GridCooldown
		t1Dur, fwdDur, bwdDur, err := runTrainingCycle(
			cycle,
			cfg.Training.MaxCycles,
			cfg.Training.BatchSize,
			time.Duration(cfg.Training.BatchFlushMS)*time.Millisecond,
			cfg.Data.SourceTransition,
			cfg.Data,
			cfg.Data.TargetColIndex,
			cfg.Network.Layers,
			edgeStates,
			dataFilename,
			totalRows,
			pwReads,
			pwUpdates,
			cfg.Blueprint.Mode,
			&cyclePeakGoroutines,
			&cyclePeakHeapAlloc,
		)
		if err != nil {
			fmt.Printf("Engine Failed at cycle %d: %v\n", cycle, err)
			return
		}

		// After each cycle, snapshot the learned weights and evaluate MSE.
		// In "lut" mode we read the LUT bins; in "bspline" mode we read the B-spline knots.
		var cycleLuts map[string]*LutWeights
		var cycleSplines map[string]*SplineWeights
		var trainMSE float64
		if cfg.Blueprint.Mode == "lut" {
			cycleLuts = make(map[string]*LutWeights)
			for edgeID, ch := range pwReads {
				cycleLuts[edgeID] = readLutSnapshot(ch)
			}
			trainMSE = computeMSELut(rows, cfg.Network.Layers, cycleLuts)
		} else {
			cycleSplines = make(map[string]*SplineWeights)
			for edgeID, ch := range pwReads {
				cycleSplines[edgeID] = readWeightSnapshot(ch)
			}
			trainMSE = computeMSE(rows, cfg.Network.Layers, cycleSplines)
		}

		trainMSEHistory[cycle] = trainMSE
		gridSizeHistory[cycle] = currentGridSize

		var testMSE float64
		if testRows != nil {
			if cfg.Blueprint.Mode == "lut" {
				testMSE = computeMSELut(testRows, cfg.Network.Layers, cycleLuts)
			} else {
				testMSE = computeMSE(testRows, cfg.Network.Layers, cycleSplines)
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

		updatePeakResources(&cyclePeakGoroutines, &cyclePeakHeapAlloc)
		if cyclePeakGoroutines > peakGoroutines {
			peakGoroutines = cyclePeakGoroutines
		}
		if cyclePeakHeapAlloc > peakHeapAlloc {
			peakHeapAlloc = cyclePeakHeapAlloc
		}

		var cycleMemEnd runtime.MemStats
		runtime.ReadMemStats(&cycleMemEnd)

		cycleGoroutineHistory[cycle] = cyclePeakGoroutines
		cycleHeapAllocHistory[cycle] = cyclePeakHeapAlloc
		cycleMemChurnHistory[cycle] = cycleMemEnd.TotalAlloc - cycleMemStart.TotalAlloc
		cycleHeapEndHistory[cycle] = cycleMemEnd.Alloc

		cycleDuration := time.Since(cycleStart)
		cycleDurationHistory[cycle] = cycleDuration
		cycleT1DurHistory[cycle] = float64(t1Dur.Nanoseconds()) / 1e6
		cycleFwdDurHistory[cycle] = float64(fwdDur.Nanoseconds()) / 1e6
		cycleBwdDurHistory[cycle] = float64(bwdDur.Nanoseconds()) / 1e6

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
				fmt.Printf("[Cycle %d/%d | bins=%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train) [duration: %s]\n",
					cycle, cfg.Training.MaxCycles, edgeStates[0].LutBins, trainMSE, testMSE, arrow, math.Abs(reduction), cycleDuration)
			} else {
				fmt.Printf("[Cycle %d/%d | grid=%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train) [duration: %s]\n",
					cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, testMSE, arrow, math.Abs(reduction), cycleDuration)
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
						printHiddenDomainDiagnostics(rows, cfg.Network.Layers, cycleSplines, cycle)
					}

					// Print the current gap alongside the rolling average to make it clear that the trigger is gated.
					fmt.Printf("[Overfitting at cycle %d] rolling avgGap=%.2f%% (current genGap=%.2f%%) > threshold=%.2f%%. Reducing grid...\n",
						cycle, avgGap*100, ((testMSE-trainMSE)/trainMSE)*100, cfg.Splines.ReduceThreshold*100)

					edgeStates, reduced := reduceAllWeights(
						edgeStates,
						cfg.Splines.LRScaleOnExtend,
						reduceChans,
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
				fmt.Printf("[Cycle %d/%d | bins=%d] MSE: %.6f  (%s %.2f%% from previous) [duration: %s]\n",
					cycle, cfg.Training.MaxCycles, edgeStates[0].LutBins, trainMSE, arrow, math.Abs(reduction), cycleDuration)
			} else {
				fmt.Printf("[Cycle %d/%d | grid=%d] MSE: %.6f  (%s %.2f%% from previous) [duration: %s]\n",
					cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, arrow, math.Abs(reduction), cycleDuration)
			}
		}

		if cycle >= cfg.Training.MinCycles && prevMSE > 0 {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement >= 0 && improvement < cfg.Training.ConvergenceEps {
				// Three-way branch: grid extend, continue training, or final convergence
				if anyEdgeCanExtend(edgeStates) && canGridAdapt {
					// Grid extension: extend to finer resolution and continue training
					if cfg.Blueprint.Mode != "lut" {
						printHiddenDomainDiagnostics(rows, cfg.Network.Layers, cycleSplines, cycle)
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
						extendChans,
					)
					if !extended {
						continue
					}
					currentGridSize = edgeStates[0].GridSize
					currentLearningRate = edgeStates[0].LearningRate
					gridEventHistory[cycle] = "extend"
					lastGridEventCycle = cycle
					// Reset convergence tracking: measure improvement from this new baseline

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

	overallDuration := time.Since(trainingStart)
	var finalMem runtime.MemStats
	runtime.ReadMemStats(&finalMem)
	if finalMem.Alloc > peakHeapAlloc {
		peakHeapAlloc = finalMem.Alloc
	}

	fmt.Println("\n--- Final MSE History ---")
	if testRows != nil {
		if cfg.Blueprint.Mode == "lut" {
			fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f  (bins=%d, duration: %s)\n", trainMSEHistory[0], testMSEHistory[0], edgeStates[0].LutBins, cycleDurationHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (bins=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], testMSEHistory[cycle], edgeStates[0].LutBins, cycleDurationHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (%.2f%% train improvement, bins=%d, duration: %s)\n",
					cycle, trainMSEHistory[cycle], testMSEHistory[cycle], reduction, edgeStates[0].LutBins, cycleDurationHistory[cycle])
			}
		} else {
			fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f  (grid=%d, duration: %s)\n", trainMSEHistory[0], testMSEHistory[0], gridSizeHistory[0], cycleDurationHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (grid=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], testMSEHistory[cycle], gridSizeHistory[cycle], cycleDurationHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (%.2f%% train improvement, grid=%d, duration: %s)\n",
					cycle, trainMSEHistory[cycle], testMSEHistory[cycle], reduction, gridSizeHistory[cycle], cycleDurationHistory[cycle])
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
			fmt.Printf("Cycle 0 (initial):   %.6f  (bins=%d, duration: %s)\n", trainMSEHistory[0], edgeStates[0].LutBins, cycleDurationHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             %.6f  (bins=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], edgeStates[0].LutBins, cycleDurationHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement, bins=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], reduction, edgeStates[0].LutBins, cycleDurationHistory[cycle])
			}
		} else {
			fmt.Printf("Cycle 0 (initial):   %.6f  (grid=%d, duration: %s)\n", trainMSEHistory[0], gridSizeHistory[0], cycleDurationHistory[0])
			for cycle := 1; cycle <= actualCycles; cycle++ {
				if trainMSEHistory[cycle-1] == 0 {
					fmt.Printf("Cycle %d:             %.6f  (grid=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], gridSizeHistory[cycle], cycleDurationHistory[cycle])
					continue
				}
				reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
				fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement, grid=%d, duration: %s)\n", cycle, trainMSEHistory[cycle], reduction, gridSizeHistory[cycle], cycleDurationHistory[cycle])
			}
		}

		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		if cfg.Blueprint.Mode == "lut" {
			fmt.Printf("Final lut_bins: %d\n", edgeStates[0].LutBins)
		} else {
			fmt.Printf("Final gridSize: %d\n", finalGrid)
		}
	}

	fmt.Println("\n[Training Resource Usage]")
	fmt.Printf("  Logical CPUs: %d\n", logicalCPUs)
	fmt.Printf("  Peak Goroutines: %d\n", peakGoroutines)
	fmt.Printf("  Peak Heap Alloc: %s\n", formatBytes(peakHeapAlloc))
	fmt.Printf("  Total Alloc: %s\n", formatBytes(finalMem.TotalAlloc))
	fmt.Printf("  System Memory: %s\n", formatBytes(finalMem.Sys))
	fmt.Printf("  Total Duration: %s\n", overallDuration)

	// Pass weight read channels to writeResultsOutputs.
	// Fresh weights will be read from P_W goroutines at export time,
	// ensuring we capture the current state after final grid extension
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
		cycleDurationHistory,
		cycleGoroutineHistory,
		cycleHeapAllocHistory,
		cycleMemChurnHistory,
		cycleHeapEndHistory,
		cycleT1DurHistory,
		cycleFwdDurHistory,
		cycleBwdDurHistory,
		overallDuration.String(),
		peakGoroutines,
		formatBytes(peakHeapAlloc),
		formatBytes(finalMem.TotalAlloc),
		formatBytes(finalMem.Sys),
		logicalCPUs,
		testRows != nil,
		currentLearningRate,
		pwReads,
	)

	for _, ch := range pwReads {
		close(ch)
	}
	// pwUpdates channels are now closed by TBatchUpdateTransition when
	// the upstream pGradDelta closes. Do not double-close.
	for _, ch := range pwExtends {
		close(ch)
	}
	for _, ch := range pwReduces {
		close(ch)
	}
	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}

func runTrainingCycle(
	cycle, numCycles int,
	batchSize int,
	batchFlushInterval time.Duration,
	sourceTransition string,
	dataCfg DataConfig,
	targetColIndex int,
	layers []int,
	edges []ResolvedEdgeConfig,
	dataFilename string,
	totalRows int,
	pwReads map[string]chan WeightReadRequest,
	pwUpdates map[string]chan AveragedGradRequest,
	mode string,
	peakGoroutines *int,
	peakHeapAlloc *uint64,
) (time.Duration, time.Duration, time.Duration, error) {
	cycleStart := time.Now()
	fmt.Printf("\n--- Running Cycle %d/%d ---\n", cycle, numCycles)

	// Build a map of edge configurations for convenient O(1) key-based lookup
	edgesMap := make(map[string]ResolvedEdgeConfig)
	for _, e := range edges {
		edgesMap[e.EdgeID] = e
	}

	// p1Place is the generic buffered channel between T1 (CSV reader) and T2 (stamper).
	p1Place := NewP1RawDataPlace(10)

	type t1Result struct {
		err error
		dur time.Duration
	}
	t1Chan := make(chan Token[ForwardPayload], 10)
	t1ErrCh := make(chan t1Result, 1) // buffered: T1 sends once, we read once
	go func() {
		var err error
		if sourceTransition == "T1_LoadFormulaeTransition" {
			err = T1LoadFormulaeTransition(context.Background(), dataCfg, batchSize, t1Chan)
		} else {
			err = T1LoadCSVTransition(context.Background(), dataFilename, batchSize, targetColIndex, layers[len(layers)-1], batchFlushInterval, t1Chan)
		}
		// Close the channel so the bridge loop terminates.
		close(t1Chan)
		t1ErrCh <- t1Result{err: err, dur: time.Since(cycleStart)} // send nil on success, or the error on failure
	}()

	// Bridge t1Chan to p1Place.Queue
	go func() {
		for tok := range t1Chan {
			p1Place.Queue <- tok
		}
		// Close the destination queue so T3's range loop terminates after the last batch is drained.
		close(p1Place.Queue)
	}()

	s3Fanouts := make([]*BroadcastPlace[ForwardPayload], layers[0])
	for i := 0; i < layers[0]; i++ {
		s3Fanouts[i] = NewBroadcastPlace[ForwardPayload](fmt.Sprintf("S3_%d", i), 10, layers[1])
		go s3Fanouts[i].Run(context.Background())
	}

	layer1EdgeCount := layers[0] * layers[1]
	s10Fanout := NewBroadcastPlace[ForwardPayload]("S10", 20, layer1EdgeCount)
	go s10Fanout.Run(context.Background())

	// Allocate hidden layer places slices:
	// We need L-1 intermediate layer channels (index 0 to L-2).
	pHIn := make([][]*Place[ForwardPayload], len(layers)-2)
	pH := make([][]*BroadcastPlace[ForwardPayload], len(layers)-2)
	phVault := make([][]*BroadcastPlace[ForwardPayload], len(layers)-2)
	pGradIn := make([][]*Place[GradientPayload], len(layers)-2)
	pGrad := make([][]*BroadcastPlace[GradientPayload], len(layers)-2)

	var wg sync.WaitGroup

	for l := 1; l < len(layers)-1; l++ {
		dim := layers[l]
		pHIn[l-1] = make([]*Place[ForwardPayload], dim)
		pH[l-1] = make([]*BroadcastPlace[ForwardPayload], dim)
		phVault[l-1] = make([]*BroadcastPlace[ForwardPayload], dim)
		pGradIn[l-1] = make([]*Place[GradientPayload], dim)
		pGrad[l-1] = make([]*BroadcastPlace[GradientPayload], dim)
		numGradConsumers := layers[l-1] // one layer-1 backprop edge per input feature

		for node := 0; node < dim; node++ {
			pGradIn[l-1][node] = NewPlace[GradientPayload](
				fmt.Sprintf("p_grad_in[%d][%d]", l-1, node),
				20,
			)
			pGrad[l-1][node] = NewBroadcastPlace[GradientPayload](
				fmt.Sprintf("p_grad[%d][%d]", l-1, node),
				20,
				numGradConsumers,
			)
			go pGrad[l-1][node].Run(context.Background())

			wg.Add(1)
			go RunGradFanInAggregator(
				context.Background(),
				pGradIn[l-1][node],
				pGrad[l-1][node],
				layers[l+1], // numInputs: one layer-2 backprop edge per output node
				node,        // hiddenIndex: node slot
				totalRows,
				&wg,
			)
			pHIn[l-1][node] = NewPlace[ForwardPayload](
				fmt.Sprintf("p_h_in[%d][%d]", l-1, node),
				20,
			)
			numPHConsumers := layers[l+1]
			pH[l-1][node] = NewBroadcastPlace[ForwardPayload](
				fmt.Sprintf("p_h[%d][%d]", l-1, node),
				20,
				numPHConsumers,
			)
			go pH[l-1][node].Run(context.Background())

			wg.Add(1)
			go RunFanInAggregator(
				context.Background(),
				pHIn[l-1][node],
				pH[l-1][node],
				layers[l-1],
				node,
				totalRows,
				SumStrategy[float64]{},
				&wg,
			)
			// numConsumers for the vault equals the fan-out to the next layer.
			numVaultConsumers := layers[l+1]
			phVault[l-1][node] = NewBroadcastPlace[ForwardPayload](
				fmt.Sprintf("phVault[%d][%d]", l-1, node),
				20,
				numVaultConsumers,
			)
			go phVault[l-1][node].Run(context.Background())

			// Spawn Place actors
			// SESSION C.2c: P_H_HiddenPlace actor is no longer launched.
			// Forward edges now write into p_h_in[l-1][node]; FanInAggregator
			// sums contributions and emits into p_h[l-1][node] BroadcastPlace.

			// SESSION C.2a: P_H_VaultPlace actor is no longer launched.
			// Backprop edges now read basis vectors from phVault[l-1][node]
			// via BroadcastPlace subscribers.
		}

		// SESSION D: P_Grad_GradientPlace actor is no longer launched.
		// Layer-1 backprop edges now read gradients from pGrad[l-1] BroadcastPlace subscribers.
	}

	p4Ingress := NewPlace[ForwardPayload]("p4_in", 20)
	p4Requests := make(chan AggregatedTokenRequest, 20)
	go P4AggregationPlace(p4Ingress, p4Requests, layers[len(layers)-2])

	// SESSION E: Replace P_Loss actor with BroadcastPlace[ErrorPayload].
	// numLossConsumers = number of last-layer backprop edges (hidden nodes × output nodes).
	numLossConsumers := layers[len(layers)-2] * layers[len(layers)-1]
	pLoss := NewBroadcastPlace[ErrorPayload](
		"p_loss",
		20,
		numLossConsumers,
	)
	go pLoss.Run(context.Background())

	// Dynamic WaitGroup Adding & Spawn Forward transitions:
	wg.Add(1)
	go T3SplitterTransition(p1Place, s3Fanouts, s10Fanout, totalRows, &wg)

	// Track subscriber index per p_h -- each forward edge for layer l > 0
	// gets a distinct subscriber slot on p_h at layer l-1.
	phSubCounters := make([][]int, len(layers)-2)
	for ll := range phSubCounters {
		phSubCounters[ll] = make([]int, layers[ll+1])
	}

	ctx := context.Background()
	for l := 0; l < len(layers)-1; l++ {
		inDim := layers[l]
		outDim := layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)

				var srcStream <-chan Token[ForwardPayload]
				if l == 0 {
					srcStream = s3Fanouts[i].Subscriber(j)
				} else {
					srcStream = pH[l-1][i].Subscriber(phSubCounters[l-1][i])
					phSubCounters[l-1][i]++
				}

				var vaultBcast *BroadcastPlace[ForwardPayload]
				if l > 0 && j == 0 {
					vaultBcast = phVault[l-1][i]
				}

				var dstPlc *Place[ForwardPayload]
				if l < len(layers)-2 {
					dstPlc = pHIn[l][j]
				} else {
					dstPlc = p4Ingress
				}

				wg.Add(1)
				if mode == "lut" {
					tFwd := NewLutForwardEdgeTransition(i, j, "T4_"+edgeID)
					go tFwd.Run(srcStream, pwReads[edgeID], dstPlc, vaultBcast, totalRows, &wg)
				} else if mode == "lut_v2" {
					// SESSION G: EdgeTransitionWorker with LutEdgeBehaviour
					worker := NewEdgeTransitionWorker(i, j, "T4_"+edgeID, NewLutEdgeBehaviour())
					go worker.Run(ctx, srcStream, pwReads[edgeID], dstPlc, vaultBcast, &wg)
				} else if mode == "spline_v2" {
					// SESSION G: EdgeTransitionWorker with SplineEdgeBehaviour
					edgeConf := edgesMap["T4_"+edgeID]
					worker := NewEdgeTransitionWorker(i, j, "T4_"+edgeID,
						NewSplineEdgeBehaviour(edgeConf.Order, edgeConf.GridSize))
					go worker.Run(ctx, srcStream, pwReads[edgeID], dstPlc, vaultBcast, &wg)
				} else {
					tFwd := NewForwardEdgeTransition(i, j, "T4_"+edgeID)
					go tFwd.Run(srcStream, pwReads[edgeID], dstPlc, vaultBcast, totalRows, &wg)
				}
			}
		}
	}

	fwdDone := make(chan time.Duration, 1)
	fwdSignal := make(chan struct{})
	go func() {
		<-fwdSignal
		fwdDone <- time.Since(cycleStart)
	}()

	wg.Add(1)
	go T5SumTransition(
		p4Requests,
		pLoss, // SESSION E: new BroadcastPlace path
		totalRows,
		fwdSignal,
		&wg,
	)

	// Spawn Backprop edge transitions:
	layer1BasisSub := 0
	lossSubCounter := 0
	// Track subscriber index per phVault — each backprop edge for layer l
	// gets a distinct subscriber slot on the vault at layer l-1.
	phVaultSubCounters := make([][]int, len(layers)-2)
	for ll := range phVaultSubCounters {
		phVaultSubCounters[ll] = make([]int, layers[ll+1])
	}
	gradSubCounters := make([][]int, len(layers)-2)
	for ll := range gradSubCounters {
		gradSubCounters[ll] = make([]int, layers[ll+1])
	}
	for l := len(layers) - 2; l >= 0; l-- {
		inDim := layers[l]
		outDim := layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				edgeConf := edgesMap[edgeID]

				var pLossStream <-chan Token[ErrorPayload]
				if l == len(layers)-2 {
					// SESSION E: route error read to BroadcastPlace subscriber.
					pLossStream = pLoss.Subscriber(lossSubCounter)
					lossSubCounter++
				}

				var basisStream <-chan Token[ForwardPayload]
				var inputIndex int
				if l == 0 {
					basisStream = s10Fanout.Subscriber(layer1BasisSub)
					layer1BasisSub++
					inputIndex = i
				} else {
					// SESSION C.2a: read basis from phVault BroadcastPlace subscriber.
					basisStream = phVault[l-1][i].Subscriber(phVaultSubCounters[l-1][i])
					phVaultSubCounters[l-1][i]++
					inputIndex = 0
				}

				var pGradStream <-chan Token[GradientPayload]
				if l < len(layers)-2 { // hidden layer backprop
					// SESSION D: route gradient read to new BroadcastPlace subscriber.
					// 'j' is the downstream hidden node whose gradient we need to read
					pGradStream = pGrad[l][j].Subscriber(gradSubCounters[l][j])
					gradSubCounters[l][j]++
				}

				var gradPlc *Place[GradientPayload]
				if l > 0 { // layer-2 edges that emit upstream gradients
					// 'i' is the upstream hidden node whose gradient we are emitting
					gradPlc = pGradIn[l-1][i]
				}

				trueEdgeIdx := 0
				for prevL := 0; prevL < l; prevL++ {
					trueEdgeIdx += layers[prevL] * layers[prevL+1]
				}
				trueEdgeIdx += i*outDim + j

				// Create P_GradDelta place (channel) for this edge.
				pGradDeltaCh := make(chan GradientDeltaRequest, 20)

				// Boot T_BatchUpdateTransition for this edge.
				go TBatchUpdateTransition(ctx, trueEdgeIdx, batchSize, pGradDeltaCh, pwUpdates[edgeID])

				wg.Add(1)
				if mode == "lut" {
					tBack := NewLutBackpropEdgeTransition(inputIndex, i, j, "T7_"+edgeID, edgeConf.LearningRate)
					go tBack.Run(
						pLossStream,
						pGradStream,
						basisStream,
						pwReads[edgeID],
						pGradDeltaCh,
						gradPlc,
						totalRows,
						&wg,
					)
				} else {
					tBack := NewBackpropEdgeTransition(inputIndex, i, j, "T7_"+edgeID, edgeConf.LearningRate, edgeConf.GridSize, edgeConf.Order)
					go tBack.Run(
						pLossStream,
						pGradStream,
						basisStream,
						pwReads[edgeID],
						pGradDeltaCh,
						gradPlc,
						totalRows,
						&wg,
					)
				}
			}
		}
	}
	updatePeakResources(peakGoroutines, peakHeapAlloc)
	wg.Wait()
	bwdDur := time.Since(cycleStart)

	t1Res := <-t1ErrCh
	if t1Res.err != nil {
		return 0, 0, 0, fmt.Errorf("T1 CSV ingestion failed: %w", t1Res.err)
	}
	fwdDur := <-fwdDone

	// Close all typed fan-out inputs.
	for _, bp := range s3Fanouts {
		bp.Close()
	}
	s10Fanout.Close()

	for _, layerPlaces := range phVault {
		for _, bp := range layerPlaces {
			bp.Close()
		}
	}
	pLoss.Close()

	close(p4Requests)
	close(p4Ingress.Queue)

	time.Sleep(50 * time.Millisecond)

	if cycle == 2 {
		_ = pprof.Lookup("goroutine").WriteTo(os.Stdout, 1)
	}
	return t1Res.dur, fwdDur, bwdDur, nil
}

type edgeLutWeightsExport struct {
	MinX float64   `json:"min_x"`
	MaxX float64   `json:"max_x"`
	LUT  []float64 `json:"lut"`
}

type finalLutWeightsExport struct {
	NumBins int                             `json:"num_bins"`
	Edges   map[string]edgeLutWeightsExport `json:"edges"`
}

// getExportKey maps dynamic edge IDs (like L1_00) to legacy naming conventions (like w00/l00)
// if and only if the network shape matches the classic [2, 2, 1] topology.
// This preserves backward-compatibility with downstream notebooks and visualizers.
func getExportKey(edgeID string, layers []int, mode string) string {
	if len(layers) == 3 && layers[0] == 2 && layers[1] == 2 && layers[2] == 1 {
		prefix := "w"
		if mode == "lut" {
			prefix = "l"
		}
		switch edgeID {
		case "L1_00":
			return prefix + "00"
		case "L1_01":
			return prefix + "01"
		case "L1_10":
			return prefix + "10"
		case "L1_11":
			return prefix + "11"
		case "L2_00":
			return prefix + "20"
		case "L2_10":
			return prefix + "21"
		}
	}
	return edgeID
}

// writeFinalLutWeightsJSON writes the final network weights in LUT mode to a JSON file.
// It converts internal scaling back to floating point space for export.
func writeFinalLutWeightsJSON(path string, layers []int, luts map[string]*LutWeights) error {
	edgesMap := make(map[string]edgeLutWeightsExport)
	var anyLw *LutWeights
	for edgeID, lw := range luts {
		anyLw = lw
		multiplier := float64(int(1 << lw.ScaleShift))
		minX := float64(lw.MinX) / multiplier
		maxX := float64(lw.MaxX) / multiplier

		lut := make([]float64, len(lw.LUT))
		for i, val := range lw.LUT {
			lut[i] = float64(val) / multiplier
		}

		key := getExportKey(edgeID, layers, "lut")
		edgesMap[key] = edgeLutWeightsExport{
			MinX: minX,
			MaxX: maxX,
			LUT:  lut,
		}
	}

	numBins := 0
	if anyLw != nil {
		numBins = int(anyLw.NumBins)
	}

	payload := finalLutWeightsExport{
		NumBins: numBins,
		Edges:   edgesMap,
	}

	fmt.Printf("\n[Weights Export]\n")
	l1Edges := layers[0] * layers[1]
	l2Edges := layers[1] * layers[2]
	fmt.Printf("  Layer 1: %d edges, bins=%d\n", l1Edges, numBins)

	var sampleLw *LutWeights
	for edgeID, lw := range luts {
		if len(layers) > 2 && (edgeID == "L2_00" || edgeID == fmt.Sprintf("L%d_00", len(layers)-1)) {
			sampleLw = lw
			break
		}
	}
	if sampleLw != nil {
		multiplier := float64(int(1 << sampleLw.ScaleShift))
		fmt.Printf("  Layer %d: %d edges, domain=[%.4f, %.4f]\n", len(layers)-1, l2Edges, float64(sampleLw.MinX)/multiplier, float64(sampleLw.MaxX)/multiplier)
	} else {
		fmt.Printf("  Layer %d: %d edges\n", len(layers)-1, l2Edges)
	}
	fmt.Printf("  Results written to: %s\n", path)

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(payload)
}

// writeLutPredictionsCSV evaluates the final KAN model in LUT mode for all rows and writes predictions to CSV.
func writeLutPredictionsCSV(
	path string,
	rows []csvRow,
	layers []int,
	luts map[string]*LutWeights,
) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("failed to create predictions file: %w", err)
	}
	defer func() { _ = file.Close() }()

	writer := csv.NewWriter(file)
	header := make([]string, 0, layers[0]+2)
	for i := 0; i < layers[0]; i++ {
		header = append(header, fmt.Sprintf("x%d", i))
	}
	header = append(header, "y_actual", "y_predicted")
	if err := writer.Write(header); err != nil {
		return fmt.Errorf("failed to write predictions CSV header: %w", err)
	}

	for _, row := range rows {
		pred := evaluateNetworkLut(row.X, layers, luts)

		record := make([]string, 0, layers[0]+2)
		for _, xVal := range row.X {
			record = append(record, fmt.Sprintf("%.6f", xVal))
		}
		record = append(record,
			fmt.Sprintf("%.6f", row.Y),
			fmt.Sprintf("%.6f", pred),
		)

		if err := writer.Write(record); err != nil {
			return fmt.Errorf("failed to write predictions CSV row: %w", err)
		}
	}

	writer.Flush()
	return writer.Error()
}

// readWeightSnapshot requests the current SplineWeights state from a weight place goroutine.
func readWeightSnapshot(reads chan<- WeightReadRequest) *SplineWeights {
	inbox := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox}
	return <-inbox
}

// readLutSnapshot requests the current LutWeights state from a weight place goroutine.
func readLutSnapshot(reads chan<- WeightReadRequest) *LutWeights {
	inbox := make(chan *LutWeights, 1)
	reads <- WeightReadRequest{ReplyToLut: inbox}
	return <-inbox
}

// evaluateNetworkLut computes the output of the multi-layer KAN LUT network for a single input vector.
func evaluateNetworkLut(x []float64, layers []int, luts map[string]*LutWeights) float64 {
	currentActivations := make([]float64, len(x))
	copy(currentActivations, x)

	for l := 0; l < len(layers)-1; l++ {
		inDim := layers[l]
		outDim := layers[l+1]
		nextActivations := make([]float64, outDim)

		for j := 0; j < outDim; j++ {
			sum := 0.0
			for i := 0; i < inDim; i++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				lw := luts[edgeID]
				multiplier := float64(int(1 << lw.ScaleShift))

				xQuant := int32(math.Round(currentActivations[i] * multiplier))
				idx := GetLutIndex(xQuant, lw.MinX, lw.MaxX, lw.NumBins)
				phi := lw.LUT[idx]
				sum += float64(phi) / multiplier
			}
			nextActivations[j] = sum
		}
		currentActivations = nextActivations
	}

	return currentActivations[0]
}

// computeMSELut evaluates the general KAN network using discrete LUT bin lookups recursively.
func computeMSELut(rows []csvRow, layers []int, luts map[string]*LutWeights) float64 {
	if len(rows) == 0 {
		return 0
	}
	sum := 0.0
	for _, row := range rows {
		pred := evaluateNetworkLut(row.X, layers, luts)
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
	TotalDuration   string  `json:"total_duration"`
	PeakGoroutines  int     `json:"peak_goroutines"`
	PeakHeapAlloc   string  `json:"peak_heap_alloc"`
	TotalAlloc      string  `json:"total_alloc"`
	SystemMemory    string  `json:"system_memory"`
	LogicalCPUs     int     `json:"logical_cpus"`
}

// writeResultsOutputs handles saving all training results, history, configuration metadata, and learned weights.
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
	cycleDurationHistory []time.Duration,
	cycleGoroutineHistory []int,
	cycleHeapAllocHistory []uint64,
	cycleMemChurnHistory []uint64,
	cycleHeapEndHistory []uint64,
	cycleT1DurHistory []float64,
	cycleFwdDurHistory []float64,
	cycleBwdDurHistory []float64,
	overallDuration string,
	peakGoroutines int,
	peakHeapAlloc string,
	totalAlloc string,
	systemMemory string,
	logicalCPUs int,
	hasTest bool,
	learningRate float64,
	pwReads map[string]chan WeightReadRequest,
) {
	resultsDir := cfg.Output.ResultsDir
	if err := os.MkdirAll(resultsDir, 0755); err != nil {
		fmt.Printf("[Warning] could not create results directory: %v\n", err)
		return
	}

	var cycleLuts map[string]*LutWeights
	var cycleSplines map[string]*SplineWeights

	if cfg.Blueprint.Mode == "lut" {
		cycleLuts = make(map[string]*LutWeights)
		for edgeID, ch := range pwReads {
			cycleLuts[edgeID] = readLutSnapshot(ch)
		}
	} else {
		cycleSplines = make(map[string]*SplineWeights)
		for edgeID, ch := range pwReads {
			cycleSplines[edgeID] = readWeightSnapshot(ch)
		}
	}

	if cfg.Output.SaveHistory {
		mseCSVPath := resultPath(resultsDir, prefix, "mse_history.csv")
		if err := writeMSEHistoryCSV(mseCSVPath, trainMSEHistory, testMSEHistory, gridSizeHistory, gridEventHistory, cycleDurationHistory, cycleGoroutineHistory, cycleHeapAllocHistory, cycleMemChurnHistory, cycleHeapEndHistory, cycleT1DurHistory, cycleFwdDurHistory, cycleBwdDurHistory, actualCycles, hasTest); err != nil {
			fmt.Printf("[Warning] could not write %s: %v\n", mseCSVPath, err)
		}
	}

	if cfg.Output.SaveWeights {
		finalWeightsPath := resultPath(resultsDir, prefix, "final_weights.json")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeFinalLutWeightsJSON(finalWeightsPath, cfg.Network.Layers, cycleLuts); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
			}
		} else {
			if err := writeFinalWeightsJSON(finalWeightsPath, finalGridSize, cfg.Splines.Order, cfg.Network.Layers, cycleSplines); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
			}
		}
	}

	if cfg.Output.SaveTest && hasTest && len(testRows) > 0 {
		testPredPath := resultPath(resultsDir, prefix, "test_predictions.csv")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeLutPredictionsCSV(testPredPath, testRows, cfg.Network.Layers, cycleLuts); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", testPredPath, err)
			}
		} else {
			if err := writePredictionsCSV(testPredPath, testRows, cfg.Network.Layers, cycleSplines); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", testPredPath, err)
			}
		}
	}

	if cfg.Output.SaveTrain && len(rows) > 0 {
		trainPredPath := resultPath(resultsDir, prefix, "train_predictions.csv")
		if cfg.Blueprint.Mode == "lut" {
			if err := writeLutPredictionsCSV(trainPredPath, rows, cfg.Network.Layers, cycleLuts); err != nil {
				fmt.Printf("[Warning] could not write %s: %v\n", trainPredPath, err)
			}
		} else {
			if err := writePredictionsCSV(trainPredPath, rows, cfg.Network.Layers, cycleSplines); err != nil {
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
		TotalDuration:   overallDuration,
		PeakGoroutines:  peakGoroutines,
		PeakHeapAlloc:   peakHeapAlloc,
		TotalAlloc:      totalAlloc,
		SystemMemory:    systemMemory,
		LogicalCPUs:     logicalCPUs,
	}
	config.Blueprint.Name = cfg.Blueprint.Name
	config.Blueprint.Description = cfg.Blueprint.Description
	config.Blueprint.Version = cfg.Blueprint.Version
	if err := writeTrainingConfigJSON(trainingConfigPath, config); err != nil {
		fmt.Printf("[Warning] could not write %s: %v\n", trainingConfigPath, err)
	}

	summaryPath := resultPath(resultsDir, prefix, "summary.yaml")
	summary := TrainingSummaryExport{
		BlueprintName:  cfg.Blueprint.Name,
		Dataset:        dataset,
		TestDataset:    testDataset,
		TotalRows:      totalRows,
		FinalGridSize:  finalGridSize,
		Order:          cfg.Splines.Order,
		MaxCycles:      cfg.Training.MaxCycles,
		ActualCycles:   actualCycles,
		Converged:      converged,
		FinalTrainMSE:  trainMSEHistory[actualCycles],
		FinalTestMSE:   0,
		TotalDuration:  overallDuration,
		PeakGoroutines: peakGoroutines,
		PeakHeapAlloc:  peakHeapAlloc,
		TotalAlloc:     totalAlloc,
		SystemMemory:   systemMemory,
		LogicalCPUs:    logicalCPUs,
	}
	if hasTest && len(testMSEHistory) > actualCycles {
		summary.FinalTestMSE = testMSEHistory[actualCycles]
	}
	if err := writeSummaryYAML(summaryPath, summary); err != nil {
		fmt.Printf("[Warning] could not write %s: %v\n", summaryPath, err)
	}
}

// writeMSEHistoryCSV saves the training progress over all training cycles.
func writeMSEHistoryCSV(path string, trainMSEHistory, testMSEHistory []float64, gridSizeHistory []int, gridEventHistory []string, cycleDurationHistory []time.Duration, cycleGoroutineHistory []int, cycleHeapAllocHistory, cycleMemChurnHistory, cycleHeapEndHistory []uint64, cycleT1DurHistory, cycleFwdDurHistory, cycleBwdDurHistory []float64, actualCycles int, hasTest bool) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()

	writer := csv.NewWriter(file)
	if err := writer.Write([]string{"cycle", "train_mse", "test_mse", "grid_size", "grid_event", "duration", "t1_duration_ms", "fwd_duration_ms", "bwd_duration_ms", "peak_goroutines", "peak_heap_alloc_bytes", "memory_churn_bytes", "heap_alloc_end_bytes"}); err != nil {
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
			cycleDurationHistory[cycle].String(),
			fmt.Sprintf("%.4f", cycleT1DurHistory[cycle]),
			fmt.Sprintf("%.4f", cycleFwdDurHistory[cycle]),
			fmt.Sprintf("%.4f", cycleBwdDurHistory[cycle]),
			strconv.Itoa(cycleGoroutineHistory[cycle]),
			strconv.FormatUint(cycleHeapAllocHistory[cycle], 10),
			strconv.FormatUint(cycleMemChurnHistory[cycle], 10),
			strconv.FormatUint(cycleHeapEndHistory[cycle], 10),
		}
		if err := writer.Write(row); err != nil {
			return err
		}
	}

	writer.Flush()
	return writer.Error()
}

func formatBytes(b uint64) string {
	const unit = 1024
	if b < unit {
		return fmt.Sprintf("%d B", b)
	}
	div, exp := int64(unit), 0
	for n := b / unit; n >= unit; n /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.2f %cB", float64(b)/float64(div), "KMGTPE"[exp])
}

// TrainingSummaryExport defines the schema for the YAML summary report of the training session.
type TrainingSummaryExport struct {
	BlueprintName  string  `yaml:"blueprint_name"`
	Dataset        string  `yaml:"dataset"`
	TestDataset    string  `yaml:"test_dataset"`
	TotalRows      int     `yaml:"total_rows"`
	FinalGridSize  int     `yaml:"final_grid_size"`
	Order          int     `yaml:"order"`
	MaxCycles      int     `yaml:"max_cycles"`
	ActualCycles   int     `yaml:"actual_cycles"`
	Converged      bool    `yaml:"converged"`
	FinalTrainMSE  float64 `yaml:"final_train_mse"`
	FinalTestMSE   float64 `yaml:"final_test_mse"`
	TotalDuration  string  `yaml:"total_duration"`
	PeakGoroutines int     `yaml:"peak_goroutines"`
	PeakHeapAlloc  string  `yaml:"peak_heap_alloc"`
	TotalAlloc     string  `yaml:"total_alloc"`
	SystemMemory   string  `yaml:"system_memory"`
	LogicalCPUs    int     `yaml:"logical_cpus"`
}

func writeSummaryYAML(path string, summary TrainingSummaryExport) error {
	data, err := yaml.Marshal(summary)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func updatePeakResources(peakGoroutines *int, peakHeapAlloc *uint64) {
	if g := runtime.NumGoroutine(); g > *peakGoroutines {
		*peakGoroutines = g
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	if m.Alloc > *peakHeapAlloc {
		*peakHeapAlloc = m.Alloc
	}
}

// writeFinalWeightsJSON writes final spline weights to JSON.
func writeFinalWeightsJSON(
	path string,
	finalGrid int,
	splineOrder int,
	layers []int,
	splines map[string]*SplineWeights,
) error {
	edgesMap := make(map[string]edgeWeightsExport)
	for edgeID, w := range splines {
		key := getExportKey(edgeID, layers, "bspline")
		edgesMap[key] = edgeWeightsExport{
			Grid:    append([]float64{}, w.Grid...),
			Weights: append([]float64{}, w.Weights...),
		}
	}

	payload := finalWeightsExport{
		GridSize: finalGrid,
		Order:    splineOrder,
		Edges:    edgesMap,
	}

	fmt.Printf("\n[Weights Export]\n")
	l1Edges := layers[0] * layers[1]
	l2Edges := layers[1] * layers[2]
	fmt.Printf("  Layer 1: %d edges, grid=%d, order=%d\n", l1Edges, finalGrid, splineOrder)

	var sampleW *SplineWeights
	for edgeID, w := range splines {
		if len(layers) > 2 && (edgeID == "L2_00" || edgeID == fmt.Sprintf("L%d_00", len(layers)-1)) {
			sampleW = w
			break
		}
	}
	if sampleW != nil {
		fmt.Printf("  Layer %d: %d edges, domain=[%.4f, %.4f]\n", len(layers)-1, l2Edges, sampleW.MinX, sampleW.MaxX)
	} else {
		fmt.Printf("  Layer %d: %d edges\n", len(layers)-1, l2Edges)
	}
	fmt.Printf("  Results written to: %s\n", path)

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(payload)
}

// writePredictionsCSV evaluates final spline predictions and writes to CSV.
func writePredictionsCSV(
	path string,
	rows []csvRow,
	layers []int,
	splines map[string]*SplineWeights,
) error {
	file, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("failed to create predictions file: %w", err)
	}
	defer func() { _ = file.Close() }()

	writer := csv.NewWriter(file)
	header := make([]string, 0, layers[0]+2)
	for i := 0; i < layers[0]; i++ {
		header = append(header, fmt.Sprintf("x%d", i))
	}
	header = append(header, "y_actual", "y_predicted")
	if err := writer.Write(header); err != nil {
		return fmt.Errorf("failed to write predictions CSV header: %w", err)
	}

	for _, row := range rows {
		pred := evaluateNetwork(row.X, layers, splines)

		record := make([]string, 0, layers[0]+2)
		for _, xVal := range row.X {
			record = append(record, fmt.Sprintf("%.6f", xVal))
		}
		record = append(record,
			fmt.Sprintf("%.6f", row.Y),
			fmt.Sprintf("%.6f", pred),
		)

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
	defer func() { _ = file.Close() }()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(config)
}

// csvRow holds one parsed row from the dataset.
type csvRow struct {
	X []float64
	Y float64
}

// NodeDomain defines range boundaries.
type NodeDomain struct {
	Min float64
	Max float64
}

// estimateNodeActivation recursively estimates the activation of node 'nodeIdx' in 'layerIdx'
// under identity initialization.
func estimateNodeActivation(x []float64, layers []int, layerIdx int, nodeIdx int) float64 {
	if layerIdx == 0 {
		return x[nodeIdx]
	}
	sum := 0.0
	prevDim := layers[layerIdx-1]
	for i := 0; i < prevDim; i++ {
		sum += estimateNodeActivation(x, layers, layerIdx-1, i)
	}
	return sum
}

// estimateNodeDomains calculates the estimated activation range (min/max) for each node
// across all layers, based on the dataset rows.
func estimateNodeDomains(rows []csvRow, layers []int) [][]NodeDomain {
	domains := make([][]NodeDomain, len(layers))
	for l, dim := range layers {
		domains[l] = make([]NodeDomain, dim)
		for i := 0; i < dim; i++ {
			domains[l][i] = NodeDomain{Min: math.MaxFloat64, Max: -math.MaxFloat64}
		}
	}

	for _, row := range rows {
		for l, dim := range layers {
			for i := 0; i < dim; i++ {
				val := estimateNodeActivation(row.X, layers, l, i)
				if val < domains[l][i].Min {
					domains[l][i].Min = val
				}
				if val > domains[l][i].Max {
					domains[l][i].Max = val
				}
			}
		}
	}

	if len(rows) == 0 {
		for l, dim := range layers {
			for i := 0; i < dim; i++ {
				domains[l][i] = NodeDomain{Min: 0.0, Max: 1.0}
			}
		}
	}
	return domains
}

// evaluateNodeActivationActual calculates the actual activation of node 'nodeIdx' in 'layerIdx'
// using the current B-spline weights.
func evaluateNodeActivationActual(x []float64, layers []int, layerIdx int, nodeIdx int, splines map[string]*SplineWeights) float64 {
	if layerIdx == 0 {
		return x[nodeIdx]
	}
	sum := 0.0
	prevDim := layers[layerIdx-1]
	for i := 0; i < prevDim; i++ {
		edgeID := fmt.Sprintf("L%d_%d%d", layerIdx, i, nodeIdx)
		w := splines[edgeID]
		inVal := evaluateNodeActivationActual(x, layers, layerIdx-1, i, splines)
		sum += EvaluateSpline(inVal, w.Weights, w.Grid, w.Order)
	}
	return sum
}

// printHiddenDomainDiagnostics prints domain coverage diagnostic statistics for all hidden nodes
// across all hidden layers.
func printHiddenDomainDiagnostics(rows []csvRow, layers []int, splines map[string]*SplineWeights, cycle int) {
	if len(rows) == 0 {
		return
	}
	fmt.Printf("\n[Domain Diagnostics: Cycle %d]\n", cycle)

	for l := 1; l < len(layers)-1; l++ {
		dim := layers[l]
		fmt.Printf("  Hidden Layer %d (dimension %d):\n", l, dim)

		for i := 0; i < dim; i++ {
			minAct, maxAct := math.MaxFloat64, -math.MaxFloat64
			outCount := 0

			edgeID := fmt.Sprintf("L%d_%d0", l+1, i)
			w, exists := splines[edgeID]
			var gridMin, gridMax float64
			if exists {
				gridMin = w.Grid[w.Order]
				gridMax = w.Grid[len(w.Grid)-w.Order-1]
			}

			for _, row := range rows {
				act := evaluateNodeActivationActual(row.X, layers, l, i, splines)
				if act < minAct {
					minAct = act
				}
				if act > maxAct {
					maxAct = act
				}
				if exists && (act < gridMin || act > gridMax) {
					outCount++
				}
			}

			outPct := 100.0 * float64(outCount) / float64(len(rows))
			if exists {
				fmt.Printf("    Node %d: act range=[%.4f, %.4f], grid range=[%.4f, %.4f], out-of-grid=%.2f%%\n",
					i, minAct, maxAct, gridMin, gridMax, outPct)
			} else {
				fmt.Printf("    Node %d: act range=[%.4f, %.4f]\n", i, minAct, maxAct)
			}
		}
	}
}

// loadCSVRows reads the entire dataset into memory for verification.
func loadCSVRows(filename string) ([]csvRow, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to open %s: %w", filename, err)
	}
	defer func() { _ = file.Close() }()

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

// generateFormulaRows builds an in-memory dataset for startup diagnostics and baseline metrics
// when training uses formula-based synthetic ingestion.
func generateFormulaRows(cfg DataConfig) ([]csvRow, error) {
	seed := cfg.Seed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}

	r := rand.New(rand.NewPCG(uint64(seed), 0))
	x, y, _, err := GenerateSyntheticBatch(cfg, cfg.TotalRows, r, nil)
	if err != nil {
		return nil, err
	}

	rows := make([]csvRow, len(x))
	for i := range x {
		yVal := 0.0
		if i < len(y) && len(y[i]) > 0 {
			yVal = y[i][0]
		}
		rows[i] = csvRow{X: x[i], Y: yVal}
	}
	return rows, nil
}

// evaluateNetwork computes the output of the multi-layer KAN B-spline network for a single input vector.
func evaluateNetwork(x []float64, layers []int, splines map[string]*SplineWeights) float64 {
	currentActivations := make([]float64, len(x))
	copy(currentActivations, x)

	for l := 0; l < len(layers)-1; l++ {
		inDim := layers[l]
		outDim := layers[l+1]
		nextActivations := make([]float64, outDim)

		for j := 0; j < outDim; j++ {
			sum := 0.0
			for i := 0; i < inDim; i++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				w := splines[edgeID]
				sum += EvaluateSpline(currentActivations[i], w.Weights, w.Grid, w.Order)
			}
			nextActivations[j] = sum
		}
		currentActivations = nextActivations
	}

	return currentActivations[0]
}

// computeMSE evaluates the general multi-layer KAN B-spline network predictions.
func computeMSE(rows []csvRow, layers []int, splines map[string]*SplineWeights) float64 {
	if len(rows) == 0 {
		return 0
	}
	sum := 0.0
	for _, row := range rows {
		pred := evaluateNetwork(row.X, layers, splines)
		diff := row.Y - pred
		sum += diff * diff
	}
	return sum / float64(len(rows))
}

// countCSVRows counts data rows in a CSV file.
func countCSVRows(filename string) (int, error) {
	file, err := os.Open(filename)
	if err != nil {
		return 0, fmt.Errorf("failed to open dataset %s: %w", filename, err)
	}
	defer func() { _ = file.Close() }()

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
