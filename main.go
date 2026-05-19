package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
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
)

func main() {
	fmt.Println("=== Booting Two-Layer KAN CPN Engine (2-2-1) ===")

	dataFlag := flag.String("data", "data.csv", "dataset CSV filename")
	shortDFlag := flag.String("d", "", "dataset CSV filename (shorthand)")
	testFlag := flag.String("test", "", "test dataset CSV filename (optional)")
	flag.Parse()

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

	initialW00 := NewSplineWeights(gridSize, order)
	initialW01 := NewSplineWeights(gridSize, order)
	initialW10 := NewSplineWeights(gridSize, order)
	initialW11 := NewSplineWeights(gridSize, order)
	initialW20 := NewSplineWeights(gridSize, order)
	initialW21 := NewSplineWeights(gridSize, order)

	trainMSEHistory := make([]float64, maxCycles+1)
	trainMSEHistory[0] = computeMSE(rows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)

	var testMSEHistory []float64
	if testRows != nil {
		testMSEHistory = make([]float64, maxCycles+1)
		testMSEHistory[0] = computeMSE(testRows, &initialW00, &initialW01, &initialW10, &initialW11, &initialW20, &initialW21)
	}

	fmt.Printf("\n--- Multi-Cycle Training: convergence detection enabled ---\n")
	if testRows != nil {
		fmt.Printf("[Cycle 0] Train MSE: %.6f  Test MSE: %.6f (baseline)\n", trainMSEHistory[0], testMSEHistory[0])
	} else {
		fmt.Printf("[Cycle 0] Initial MSE: %.6f (baseline)\n", trainMSEHistory[0])
	}

	// Six persistent weight places, one per edge:
	// w00 (x0->h0), w01 (x0->h1), w10 (x1->h0), w11 (x1->h1), w20 (h0->out), w21 (h1->out)
	pw00Reads := make(chan WeightReadRequest, 20)
	pw00Updates := make(chan WeightUpdateRequest, 20)
	pw01Reads := make(chan WeightReadRequest, 20)
	pw01Updates := make(chan WeightUpdateRequest, 20)
	pw10Reads := make(chan WeightReadRequest, 20)
	pw10Updates := make(chan WeightUpdateRequest, 20)
	pw11Reads := make(chan WeightReadRequest, 20)
	pw11Updates := make(chan WeightUpdateRequest, 20)
	pw20Reads := make(chan WeightReadRequest, 20)
	pw20Updates := make(chan WeightUpdateRequest, 20)
	pw21Reads := make(chan WeightReadRequest, 20)
	pw21Updates := make(chan WeightUpdateRequest, 20)

	go P_W_SplineWeightPlace(0, NewSplineWeights(gridSize, order), pw00Reads, pw00Updates)
	go P_W_SplineWeightPlace(1, NewSplineWeights(gridSize, order), pw01Reads, pw01Updates)
	go P_W_SplineWeightPlace(2, NewSplineWeights(gridSize, order), pw10Reads, pw10Updates)
	go P_W_SplineWeightPlace(3, NewSplineWeights(gridSize, order), pw11Reads, pw11Updates)
	go P_W_SplineWeightPlace(4, NewSplineWeights(gridSize, order), pw20Reads, pw20Updates)
	go P_W_SplineWeightPlace(5, NewSplineWeights(gridSize, order), pw21Reads, pw21Updates)

	actualCycles := 0
	for cycle := 1; cycle <= maxCycles; cycle++ {
		err := runTrainingCycle(
			cycle,
			maxCycles,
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
			fmt.Printf("[Cycle %d/%d] Train MSE: %.6f  Test MSE: %.6f  (%s %.2f%% train)\n",
				cycle, maxCycles, trainMSE, testMSE, arrow, math.Abs(reduction))
		} else {
			fmt.Printf("[Cycle %d/%d] MSE: %.6f  (%s %.2f%% from previous)\n",
				cycle, maxCycles, trainMSE, arrow, math.Abs(reduction))
		}

		if cycle >= minCycles && prevMSE > 0 {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement < convergenceEps {
				fmt.Printf("\n[Converged at cycle %d] Improvement %.6f fell below threshold %.6f\n",
					cycle, improvement, convergenceEps)
				break
			}
		}

		if cycle >= maxCycles {
			fmt.Printf("\n[Max cycles reached] Stopped at cycle %d\n", maxCycles)
			break
		}
	}

	fmt.Println("\n--- Final MSE History ---")
	if testRows != nil {
		fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f\n", trainMSEHistory[0], testMSEHistory[0])
		for cycle := 1; cycle <= actualCycles; cycle++ {
			if trainMSEHistory[cycle-1] == 0 {
				fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f\n", cycle, trainMSEHistory[cycle], testMSEHistory[cycle])
				continue
			}
			reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
			fmt.Printf("Cycle %d:             Train MSE: %.6f  Test MSE: %.6f  (%.2f%% train improvement)\n",
				cycle, trainMSEHistory[cycle], testMSEHistory[cycle], reduction)
		}

		finalTrain := trainMSEHistory[actualCycles]
		finalTest := testMSEHistory[actualCycles]
		gap := 0.0
		if finalTrain > 0 {
			gap = (finalTest - finalTrain) / finalTrain * 100
		}
		fmt.Printf("\nFinal train MSE: %.6f\n", finalTrain)
		fmt.Printf("Final test  MSE: %.6f\n", finalTest)
		fmt.Printf("Generalisation gap: %.2f%%   (test MSE - train MSE) / train MSE * 100\n", gap)
	} else {
		fmt.Printf("Cycle 0 (initial):   %.6f\n", trainMSEHistory[0])
		for cycle := 1; cycle <= actualCycles; cycle++ {
			if trainMSEHistory[cycle-1] == 0 {
				fmt.Printf("Cycle %d:             %.6f\n", cycle, trainMSEHistory[cycle])
				continue
			}
			reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
			fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement)\n", cycle, trainMSEHistory[cycle], reduction)
		}
	}

	close(pw00Reads)
	close(pw00Updates)
	close(pw01Reads)
	close(pw01Updates)
	close(pw10Reads)
	close(pw10Updates)
	close(pw11Reads)
	close(pw11Updates)
	close(pw20Reads)
	close(pw20Updates)
	close(pw21Reads)
	close(pw21Updates)

	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}

func runTrainingCycle(
	cycle, numCycles int,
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

	t4_00 := NewLayer1Transition(0, 0, gridSize, order)
	t4_01 := NewLayer1Transition(0, 1, gridSize, order)
	t4_10 := NewLayer1Transition(1, 0, gridSize, order)
	t4_11 := NewLayer1Transition(1, 1, gridSize, order)

	t5_00 := NewLayer2Transition(0, gridSize, order)
	t5_10 := NewLayer2Transition(1, gridSize, order)

	t7_20 := NewLayer2BackpropTransition(0, learningRate, gridSize, order)
	t7_21 := NewLayer2BackpropTransition(1, learningRate, gridSize, order)

	t7_00 := NewLayer1BackpropTransition(0, 0, learningRate, gridSize, order)
	t7_01 := NewLayer1BackpropTransition(0, 1, learningRate, gridSize, order)
	t7_10 := NewLayer1BackpropTransition(1, 0, learningRate, gridSize, order)
	t7_11 := NewLayer1BackpropTransition(1, 1, learningRate, gridSize, order)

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
