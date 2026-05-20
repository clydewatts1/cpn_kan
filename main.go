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
	fmt.Printf("║  Splines     : gridSize=%d  order=%d  maxGridSize=%d\n",
		cfg.Splines.GridSize, cfg.Splines.Order, cfg.Splines.MaxGridSize)
	fmt.Printf("║  Training    : lr=%.4f  maxCycles=%d  minCycles=%d\n",
		cfg.Training.LearningRate, cfg.Training.MaxCycles, cfg.Training.MinCycles)
	fmt.Printf("║  Data        : %s / %s\n", cfg.Data.Train, cfg.Data.Test)
	fmt.Printf("║  Output      : %s\n", outputPattern)
	fmt.Println("╚══════════════════════════════════════════════════════════════╝")
}

// extendAllWeights sends a GridExtendRequest to all 6 P_W places,
// waits for each to confirm the extension, and returns the new grid size
// and the updated weights. Called when convergence is detected and
// currentGridSize < maxGridSize.
//
// This function orchestrates a synchronized grid extension across all edges.
// Each P_W fits its new weights to the old curve via point interpolation,
// preserving the learned function shape while giving the finer grid room to add detail.
func extendAllWeights(
	currentGridSize int,
	splineOrder int,
	extends [6]chan GridExtendRequest,
) (newGridSize int, newWeights [6]SplineWeights) {
	// Double the grid size for the next phase of training.
	newGridSize = currentGridSize * 2

	// Create a shared reply channel to collect responses from all 6 P_W places.
	replyTo := make(chan SplineWeights, 1)

	// Send grid extension request to all 6 edges and collect the fitted weights.
	for i, ext := range extends {
		ext <- GridExtendRequest{NewGridSize: newGridSize, ReplyTo: replyTo}
		newWeights[i] = <-replyTo
	}

	fmt.Printf("\n[Grid Extension] %d → %d intervals. Basis weights: %d → %d per edge.\n",
		currentGridSize, newGridSize,
		currentGridSize+splineOrder, newGridSize+splineOrder)

	return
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

	// Current grid size (starts at initial value, may increase during Phase 4).
	// We use a variable instead of a constant so we can modify it during grid extension.
	currentGridSize := cfg.Splines.GridSize
	currentLearningRate := cfg.Training.LearningRate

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

	initialW00 := NewSplineWeights(currentGridSize, cfg.Splines.Order)
	initialW01 := NewSplineWeights(currentGridSize, cfg.Splines.Order)
	initialW10 := NewSplineWeights(currentGridSize, cfg.Splines.Order)
	initialW11 := NewSplineWeights(currentGridSize, cfg.Splines.Order)
	initialW20 := NewSplineWeights(currentGridSize, cfg.Splines.Order)
	initialW21 := NewSplineWeights(currentGridSize, cfg.Splines.Order)

	trainMSEHistory := make([]float64, cfg.Training.MaxCycles+1)
	trainMSEHistory[0] = computeMSE(rows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)

	// Track which grid size was active at each cycle for clear logging.
	gridSizeHistory := make([]int, cfg.Training.MaxCycles+1)
	gridSizeHistory[0] = currentGridSize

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
	pw01Reads := make(chan WeightReadRequest, 20)
	pw01Updates := make(chan WeightUpdateRequest, 20)
	pw01Extends := make(chan GridExtendRequest, 1)
	pw10Reads := make(chan WeightReadRequest, 20)
	pw10Updates := make(chan WeightUpdateRequest, 20)
	pw10Extends := make(chan GridExtendRequest, 1)
	pw11Reads := make(chan WeightReadRequest, 20)
	pw11Updates := make(chan WeightUpdateRequest, 20)
	pw11Extends := make(chan GridExtendRequest, 1)
	pw20Reads := make(chan WeightReadRequest, 20)
	pw20Updates := make(chan WeightUpdateRequest, 20)
	pw20Extends := make(chan GridExtendRequest, 1)
	pw21Reads := make(chan WeightReadRequest, 20)
	pw21Updates := make(chan WeightUpdateRequest, 20)
	pw21Extends := make(chan GridExtendRequest, 1)

	go P_W_SplineWeightPlace(0, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw00Reads, pw00Updates, pw00Extends)
	go P_W_SplineWeightPlace(1, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw01Reads, pw01Updates, pw01Extends)
	go P_W_SplineWeightPlace(2, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw10Reads, pw10Updates, pw10Extends)
	go P_W_SplineWeightPlace(3, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw11Reads, pw11Updates, pw11Extends)
	go P_W_SplineWeightPlace(4, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw20Reads, pw20Updates, pw20Extends)
	go P_W_SplineWeightPlace(5, NewSplineWeights(currentGridSize, cfg.Splines.Order), pw21Reads, pw21Updates, pw21Extends)

	actualCycles := 0
	converged := false
	for cycle := 1; cycle <= cfg.Training.MaxCycles; cycle++ {
		err := runTrainingCycle(
			cycle,
			cfg.Training.MaxCycles,
			currentGridSize,
			cfg.Splines.Order,
			currentLearningRate,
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
		)
		if err != nil {
			fmt.Printf("Engine Failed at cycle %d: %v\n", cycle, err)
			return
		}

		cycleW00 := readWeightSnapshot(pw00Reads)
		cycleW01 := readWeightSnapshot(pw01Reads)
		cycleW10 := readWeightSnapshot(pw10Reads)
		cycleW11 := readWeightSnapshot(pw11Reads)
		cycleW20 := readWeightSnapshot(pw20Reads)
		cycleW21 := readWeightSnapshot(pw21Reads)

		trainMSE := computeMSE(rows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
		trainMSEHistory[cycle] = trainMSE
		gridSizeHistory[cycle] = currentGridSize

		var testMSE float64
		if testRows != nil {
			testMSE = computeMSE(testRows, cycleW00, cycleW01, cycleW10, cycleW11, cycleW20, cycleW21)
			testMSEHistory[cycle] = testMSE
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
			fmt.Printf("[Cycle %d/%d | grid=%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train)\n",
				cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, testMSE, arrow, math.Abs(reduction))
		} else {
			fmt.Printf("[Cycle %d/%d | grid=%d] MSE: %.6f  (%s %.2f%% from previous)\n",
				cycle, cfg.Training.MaxCycles, currentGridSize, trainMSE, arrow, math.Abs(reduction))
		}

		if cycle >= cfg.Training.MinCycles && prevMSE > 0 {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement < cfg.Training.ConvergenceEps {
				// Three-way branch: grid extend, continue training, or final convergence
				if currentGridSize < cfg.Splines.MaxGridSize {
					// Grid extension: extend to finer resolution and continue training
					fmt.Printf("[Converged at cycle %d on gridSize=%d] Extending grid...\n",
						cycle, currentGridSize)
					currentGridSize, _ = extendAllWeights(currentGridSize, cfg.Splines.Order, [6]chan GridExtendRequest{
						pw00Extends, pw01Extends, pw10Extends, pw11Extends, pw20Extends, pw21Extends,
					})
					// Reset convergence tracking: measure improvement from this new baseline
					prevMSE = trainMSE
					continue
				}
				// Final convergence: grid is at maximum resolution
				fmt.Printf("\n[Converged at cycle %d] gridSize=%d (maximum). Training complete.\n",
					cycle, currentGridSize)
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

		gap := 0.0
		if finalTrain > 0 {
			gap = (finalTest - finalTrain) / finalTrain * 100
		}
		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		fmt.Printf("Final test  MSE: %.6f\n", finalTest)
		fmt.Printf("Final gridSize: %d\n", finalGrid)
		fmt.Printf("Generalisation gap: %.2f%%   (test MSE - train MSE) / train MSE * 100\n", gap)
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

		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		fmt.Printf("Final gridSize: %d\n", finalGrid)
	}

	// Pass weight read channels to writeResultsOutputs.
	// Fresh weights will be read from P_W goroutines at export time,
	// ensuring we capture the current state after final grid extension.
	writeResultsOutputs(
		cfg,
		outputPrefix,
		dataFilename,
		cfg.Data.Test,
		totalRows,
		cfg.Splines.GridSize,
		finalGrid,
		actualCycles,
		converged,
		trainMSEHistory,
		testMSEHistory,
		gridSizeHistory,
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
	close(pw01Reads)
	close(pw01Updates)
	close(pw01Extends)
	close(pw10Reads)
	close(pw10Updates)
	close(pw10Extends)
	close(pw11Reads)
	close(pw11Updates)
	close(pw11Extends)
	close(pw20Reads)
	close(pw20Updates)
	close(pw20Extends)
	close(pw21Reads)
	close(pw21Updates)
	close(pw21Extends)

	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}

func runTrainingCycle(
	cycle, numCycles int,
	currentGridSize int,
	splineOrder int,
	learningRate float64,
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
) error {
	fmt.Printf("\n--- Running Cycle %d/%d ---\n", cycle, numCycles)

	s1Ingress := make(chan RawData, 10)
	s1Requests := make(chan RawTokenRequest, 10)
	go P1_RawDataPlace(s1Ingress, s1Requests)

	err := T1_LoadCSVTransition(dataFilename, s1Ingress)
	if err != nil {
		return fmt.Errorf("T1 failed: %w", err)
	}
	close(s1Ingress)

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

	t4_00 := NewLayer1Transition(0, 0, currentGridSize, splineOrder)
	t4_01 := NewLayer1Transition(0, 1, currentGridSize, splineOrder)
	t4_10 := NewLayer1Transition(1, 0, currentGridSize, splineOrder)
	t4_11 := NewLayer1Transition(1, 1, currentGridSize, splineOrder)

	t5_00 := NewLayer2Transition(0, currentGridSize, splineOrder)
	t5_10 := NewLayer2Transition(1, currentGridSize, splineOrder)

	t7_20 := NewLayer2BackpropTransition(0, learningRate, currentGridSize, splineOrder)
	t7_21 := NewLayer2BackpropTransition(1, learningRate, currentGridSize, splineOrder)

	t7_00 := NewLayer1BackpropTransition(0, 0, learningRate, currentGridSize, splineOrder)
	t7_01 := NewLayer1BackpropTransition(0, 1, learningRate, currentGridSize, splineOrder)
	t7_10 := NewLayer1BackpropTransition(1, 0, learningRate, currentGridSize, splineOrder)
	t7_11 := NewLayer1BackpropTransition(1, 1, learningRate, currentGridSize, splineOrder)

	var wg sync.WaitGroup
	wg.Add(2)
	wg.Add(4)
	wg.Add(2)
	wg.Add(1)
	wg.Add(2)
	wg.Add(4)

	go T2_StamperTransition(s1Requests, s2Ingress, &wg)
	go T3_SplitterTransition(s2Requests, s3Ingresses, s10Ingress, totalRows, &wg)

	go t4_00.Run(s3_0_Requests, pw00Reads, pH0Ingress, totalRows, &wg)
	go t4_01.Run(s3_0_Requests, pw01Reads, pH1Ingress, totalRows, &wg)
	go t4_10.Run(s3_1_Requests, pw10Reads, pH0Ingress, totalRows, &wg)
	go t4_11.Run(s3_1_Requests, pw11Reads, pH1Ingress, totalRows, &wg)

	go t5_00.Run(pH0Requests, pw20Reads, p4Ingress, pH0VaultIngress, totalRows, &wg)
	go t5_10.Run(pH1Requests, pw21Reads, p4Ingress, pH1VaultIngress, totalRows, &wg)

	go T5_SumTransition(p4Requests, pLossIngress, totalRows, &wg)

	go t7_20.Run(pLossRequests, pH0VaultRequests, pw20Reads, pw20Updates, pGradIngress, totalRows, &wg)
	go t7_21.Run(pLossRequests, pH1VaultRequests, pw21Reads, pw21Updates, pGradIngress, totalRows, &wg)

	go t7_00.Run(pGradRequests, s10Requests, pw00Reads, pw00Updates, totalRows, &wg)
	go t7_01.Run(pGradRequests, s10Requests, pw01Reads, pw01Updates, totalRows, &wg)
	go t7_10.Run(pGradRequests, s10Requests, pw10Reads, pw10Updates, totalRows, &wg)
	go t7_11.Run(pGradRequests, s10Requests, pw11Reads, pw11Updates, totalRows, &wg)

	wg.Wait()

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

func readWeightSnapshot(reads chan<- WeightReadRequest) *SplineWeights {
	inbox := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox}
	return <-inbox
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
	TotalCycles     int     `json:"total_cycles"`
	Converged       bool    `json:"converged"`
}

func writeResultsOutputs(
	cfg *Config,
	prefix string,
	dataset string,
	testDataset string,
	totalRows int,
	initialGridSize int,
	finalGridSize int,
	actualCycles int,
	converged bool,
	trainMSEHistory []float64,
	testMSEHistory []float64,
	gridSizeHistory []int,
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

	if cfg.Output.SaveHistory {
		mseCSVPath := resultPath(resultsDir, prefix, "mse_history.csv")
		if err := writeMSEHistoryCSV(mseCSVPath, trainMSEHistory, testMSEHistory, gridSizeHistory, actualCycles, hasTest); err != nil {
			fmt.Printf("[Warning] could not write %s: %v\n", mseCSVPath, err)
		}
	}

	if cfg.Output.SaveWeights {
		finalWeightsPath := resultPath(resultsDir, prefix, "final_weights.json")
		if err := writeFinalWeightsJSON(finalWeightsPath, finalGridSize, cfg.Splines.Order, pw00Reads, pw01Reads, pw10Reads, pw11Reads, pw20Reads, pw21Reads); err != nil {
			fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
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

func writeMSEHistoryCSV(path string, trainMSEHistory, testMSEHistory []float64, gridSizeHistory []int, actualCycles int, hasTest bool) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	if err := writer.Write([]string{"cycle", "train_mse", "test_mse", "grid_size"}); err != nil {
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
		}
		if err := writer.Write(row); err != nil {
			return err
		}
	}

	writer.Flush()
	return writer.Error()
}

func writeFinalWeightsJSON(path string, finalGrid int, splineOrder int, pw00Reads, pw01Reads, pw10Reads, pw11Reads, pw20Reads, pw21Reads chan WeightReadRequest) error {
	// Read fresh weight snapshots from all P_W goroutines at export time.
	// The P_W goroutines are still running and contain the current post-extension state.
	// This ensures we capture weights with finalGridSize + order basis values (23 for gridSize=20, order=3).
	w00 := readWeightSnapshot(pw00Reads)
	w01 := readWeightSnapshot(pw01Reads)
	w10 := readWeightSnapshot(pw10Reads)
	w11 := readWeightSnapshot(pw11Reads)
	w20 := readWeightSnapshot(pw20Reads)
	w21 := readWeightSnapshot(pw21Reads)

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

	fmt.Printf("[EXPORT DEBUG] About to export weights:\n")
	fmt.Printf("  w00: grid len=%d, weights len=%d\n", len(w00.Grid), len(w00.Weights))
	fmt.Printf("  w01: grid len=%d, weights len=%d\n", len(w01.Grid), len(w01.Weights))
	fmt.Printf("  w10: grid len=%d, weights len=%d\n", len(w10.Grid), len(w10.Weights))
	fmt.Printf("  w11: grid len=%d, weights len=%d\n", len(w11.Grid), len(w11.Weights))
	fmt.Printf("  w20: grid len=%d, weights len=%d\n", len(w20.Grid), len(w20.Weights))
	fmt.Printf("  w21: grid len=%d, weights len=%d\n", len(w21.Grid), len(w21.Weights))

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(payload)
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
