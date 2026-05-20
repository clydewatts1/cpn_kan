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

const (
	// gridSize controls how many intervals the [0,1] input domain is divided into
	// for each B-spline activation function.
	//
	// Think of it like a ruler with gridSize equal segments. Each segment gets its
	// own polynomial piece. More segments = more detail the spline can represent,
	// but also more risk of overfitting to noise in the training data.
	//
	// gridSize=5 means the ruler has 5 segments: [0,0.2], [0.2,0.4] ... [0.8,1.0]
	// This gives 8 learnable weights per edge (gridSize + order = 5 + 3 = 8).
	//
	// Increase gridSize if the network cannot capture sharp curves in the data.
	// Decrease gridSize if the generalisation gap (train vs test MSE) is too large.
	gridSize = 5

	// order is the polynomial degree of each spline piece.
	// Order 3 = cubic splines — the standard for KANs and the KAN paper default.
	//
	// A cubic polynomial (ax³ + bx² + cx + d) can represent smooth curves
	// including the sinusoidal shapes we are learning here. Lower order means
	// simpler shapes (order 1 = straight lines). Higher order can represent
	// more complex curves but is rarely needed in practice.
	//
	// Leave this at 3 unless you have a specific reason to change it.
	order = 3

	// learningRate controls how large each weight update step is during training.
	//
	// After the network makes a prediction and computes an error, it nudges each
	// weight slightly in the direction that reduces that error. learningRate is
	// the size of that nudge.
	//
	// Too high (e.g. 0.01):  weights overshoot the optimal value, MSE explodes
	// Too low  (e.g. 0.00001): weights move so slowly the model never converges
	// Just right (0.0003):   steady improvement each cycle, clean convergence
	//
	// The right value scales roughly with 1/n_samples. With 400 training samples
	// and 6 edges each doing 400 sequential updates per cycle, 0.0003 gives
	// stable learning without oscillation.
	//
	// If MSE increases between cycles — lower this value.
	// If the model hits maxCycles without converging — raise this value slightly.
	learningRate = 0.0003

	// maxCycles is the hard upper limit on training cycles.
	// One cycle = one full pass of all 400 training samples through the forward
	// pass and backward pass. This is the safety net that prevents the engine
	// from running forever if convergence is never reached.
	//
	// 100 cycles is generous for this dataset — in practice the engine converges
	// around cycle 40-60 depending on the function being learned.
	maxCycles = 100

	// minCycles forces the engine to complete at least this many cycles before
	// checking whether the model has converged.
	//
	// Why is this needed? In the first few cycles, improvement is steep and
	// somewhat noisy. Without a minimum, the convergence check might trigger
	// early on a cycle where improvement happened to be just below the threshold,
	// stopping training prematurely before the weights have settled.
	//
	// 5 cycles is enough to get past the steep early phase of learning while
	// not wasting time if the model genuinely converges quickly.
	minCycles = 5

	// convergenceEps is the threshold that defines "good enough" improvement.
	// Training stops when the per-cycle MSE improvement drops below this value.
	//
	// The check is: (prevMSE - currentMSE) / prevMSE < convergenceEps
	//
	// 0.01 means stop when improvement drops below 1% per cycle.
	//
	// Example: if MSE was 0.065 last cycle and is 0.064 this cycle:
	//   improvement = (0.065 - 0.064) / 0.065 = 0.0154 = 1.54%  → keep going
	//
	// Example: if MSE was 0.033 last cycle and is 0.0329 this cycle:
	//   improvement = (0.033 - 0.0329) / 0.033 = 0.003 = 0.3%   → stop
	//
	// Increase convergenceEps (e.g. 0.02) to stop earlier with a less precise model.
	// Decrease convergenceEps (e.g. 0.005) to keep training longer for more precision.
	convergenceEps = 0.01

	// Phase 4: grid extension
	// When the engine converges on a coarse grid, instead of shutting down,
	// it automatically refines the spline grid to a finer resolution and continues
	// training from where it left off. Grid extension doubles gridSize each time:
	// gridSize=5 → 10 → 20 → stop (maxGridSize=20)
	//
	// The mechanism: when convergence is detected and currentGridSize < maxGridSize,
	// the engine triggers GridExtendRequest to all 6 P_W places. Each P_W fits
	// new weights to the old spline curve via point interpolation, preserving
	// the learned shape while giving the finer grid room to add detail.
	maxGridSize = 20
)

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
		currentGridSize+order, newGridSize+order)

	return
}

func main() {
	fmt.Println("=== Booting Two-Layer KAN CPN Engine (2-2-1) ===")

	dataFlag := flag.String("data", "data.csv", "dataset CSV filename")
	shortDFlag := flag.String("d", "", "dataset CSV filename (shorthand)")
	testFlag := flag.String("test", "", "test dataset CSV filename (optional)")
	flag.Parse()

	// Current grid size (starts at initial value, may increase during Phase 4).
	// We use a variable instead of a constant so we can modify it during grid extension.
	currentGridSize := gridSize

	dataFilename := *dataFlag
	if *shortDFlag != "" {
		dataFilename = *shortDFlag
	}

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
	if *testFlag != "" {
		testTotalRows, err := countCSVRows(*testFlag)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
		if testTotalRows == 0 {
			fmt.Printf("Engine Failed: dataset %s contains no rows\n", *testFlag)
			return
		}
		testRows, err = loadCSVRows(*testFlag)
		if err != nil {
			fmt.Printf("Engine Failed: %v\n", err)
			return
		}
	}

	fmt.Printf("Dataset: %s (%d rows)\n", dataFilename, totalRows)

	initialW00 := NewSplineWeights(currentGridSize, order)
	initialW01 := NewSplineWeights(currentGridSize, order)
	initialW10 := NewSplineWeights(currentGridSize, order)
	initialW11 := NewSplineWeights(currentGridSize, order)
	initialW20 := NewSplineWeights(currentGridSize, order)
	initialW21 := NewSplineWeights(currentGridSize, order)

	trainMSEHistory := make([]float64, maxCycles+1)
	trainMSEHistory[0] = computeMSE(rows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)

	// Track which grid size was active at each cycle for clear logging.
	gridSizeHistory := make([]int, maxCycles+1)
	gridSizeHistory[0] = currentGridSize

	var testMSEHistory []float64
	if testRows != nil {
		testMSEHistory = make([]float64, maxCycles+1)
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

	go P_W_SplineWeightPlace(0, NewSplineWeights(currentGridSize, order), pw00Reads, pw00Updates, pw00Extends)
	go P_W_SplineWeightPlace(1, NewSplineWeights(currentGridSize, order), pw01Reads, pw01Updates, pw01Extends)
	go P_W_SplineWeightPlace(2, NewSplineWeights(currentGridSize, order), pw10Reads, pw10Updates, pw10Extends)
	go P_W_SplineWeightPlace(3, NewSplineWeights(currentGridSize, order), pw11Reads, pw11Updates, pw11Extends)
	go P_W_SplineWeightPlace(4, NewSplineWeights(currentGridSize, order), pw20Reads, pw20Updates, pw20Extends)
	go P_W_SplineWeightPlace(5, NewSplineWeights(currentGridSize, order), pw21Reads, pw21Updates, pw21Extends)

	actualCycles := 0
	converged := false
	for cycle := 1; cycle <= maxCycles; cycle++ {
		err := runTrainingCycle(
			cycle,
			maxCycles,
			currentGridSize,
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
				cycle, maxCycles, currentGridSize, trainMSE, testMSE, arrow, math.Abs(reduction))
		} else {
			fmt.Printf("[Cycle %d/%d | grid=%d] MSE: %.6f  (%s %.2f%% from previous)\n",
				cycle, maxCycles, currentGridSize, trainMSE, arrow, math.Abs(reduction))
		}

		if cycle >= minCycles && prevMSE > 0 {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement < convergenceEps {
				// Three-way branch: grid extend, continue training, or final convergence
				if currentGridSize < maxGridSize {
					// Grid extension: extend to finer resolution and continue training
					fmt.Printf("[Converged at cycle %d on gridSize=%d] Extending grid...\n",
						cycle, currentGridSize)
					currentGridSize, _ = extendAllWeights(currentGridSize, [6]chan GridExtendRequest{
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

		if cycle >= maxCycles {
			fmt.Printf("\n[Max cycles reached] Stopped at cycle %d\n", maxCycles)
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
		dataFilename,
		*testFlag,
		totalRows,
		gridSize,
		finalGrid,
		actualCycles,
		converged,
		trainMSEHistory,
		testMSEHistory,
		gridSizeHistory,
		testRows != nil,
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

	t4_00 := NewLayer1Transition(0, 0, currentGridSize, order)
	t4_01 := NewLayer1Transition(0, 1, currentGridSize, order)
	t4_10 := NewLayer1Transition(1, 0, currentGridSize, order)
	t4_11 := NewLayer1Transition(1, 1, currentGridSize, order)

	t5_00 := NewLayer2Transition(0, currentGridSize, order)
	t5_10 := NewLayer2Transition(1, currentGridSize, order)

	t7_20 := NewLayer2BackpropTransition(0, learningRate, currentGridSize, order)
	t7_21 := NewLayer2BackpropTransition(1, learningRate, currentGridSize, order)

	t7_00 := NewLayer1BackpropTransition(0, 0, learningRate, currentGridSize, order)
	t7_01 := NewLayer1BackpropTransition(0, 1, learningRate, currentGridSize, order)
	t7_10 := NewLayer1BackpropTransition(1, 0, learningRate, currentGridSize, order)
	t7_11 := NewLayer1BackpropTransition(1, 1, learningRate, currentGridSize, order)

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
	pw00Reads chan WeightReadRequest,
	pw01Reads chan WeightReadRequest,
	pw10Reads chan WeightReadRequest,
	pw11Reads chan WeightReadRequest,
	pw20Reads chan WeightReadRequest,
	pw21Reads chan WeightReadRequest,
) {
	resultsDir := "results"
	if err := os.MkdirAll(resultsDir, 0755); err != nil {
		fmt.Printf("[Warning] could not create results directory: %v\n", err)
		return
	}

	mseCSVPath := filepath.Join(resultsDir, "mse_history.csv")
	if err := writeMSEHistoryCSV(mseCSVPath, trainMSEHistory, testMSEHistory, gridSizeHistory, actualCycles, hasTest); err != nil {
		fmt.Printf("[Warning] could not write %s: %v\n", mseCSVPath, err)
	}

	finalWeightsPath := filepath.Join(resultsDir, "final_weights.json")
	if err := writeFinalWeightsJSON(finalWeightsPath, finalGridSize, order, pw00Reads, pw01Reads, pw10Reads, pw11Reads, pw20Reads, pw21Reads); err != nil {
		fmt.Printf("[Warning] could not write %s: %v\n", finalWeightsPath, err)
	}

	trainingConfigPath := filepath.Join(resultsDir, "training_config.json")
	config := trainingConfigExport{
		Dataset:         dataset,
		TestDataset:     testDataset,
		TotalRows:       totalRows,
		InitialGridSize: initialGridSize,
		FinalGridSize:   finalGridSize,
		Order:           order,
		LearningRate:    learningRate,
		MaxCycles:       maxCycles,
		MinCycles:       minCycles,
		ConvergenceEps:  convergenceEps,
		MaxGridSize:     maxGridSize,
		TotalCycles:     actualCycles,
		Converged:       converged,
	}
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
