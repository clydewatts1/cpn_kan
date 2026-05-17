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
	maxCycles      = 100  // hard cap — never run more than this
	minCycles      = 5    // always run at least this many cycles regardless of improvement
	convergenceEps = 0.01 // stop when MSE improvement between cycles drops below this
)

func main() {
	fmt.Println("=== Booting KAN CPN Engine (Convergence-Driven Training) ===")

	// ─── DATASET SELECTION ────────────────────────────────────────────────
	dateFlag := flag.String("date", "data.csv", "dataset CSV filename")
	shortDFlag := flag.String("d", "", "dataset CSV filename (shorthand)")
	testFlag := flag.String("test", "", "test dataset CSV filename (optional)")
	flag.Parse()

	dataFilename := *dateFlag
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

	fmt.Printf("Dataset: %s (%d rows)\n", dataFilename, totalRows)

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

	// ─── LOAD CSV FOR VERIFICATION ACROSS ALL CYCLES ──────────────────────
	rows, err := loadCSVRows(dataFilename)
	if err != nil {
		fmt.Printf("Engine Failed: %v\n", err)
		return
	}

	// ─── SAVE INITIAL WEIGHTS AND COMPUTE MSE AT CYCLE 0 ───────────────────
	initialW0 := NewSplineWeights(5, 3)
	initialW1 := NewSplineWeights(5, 3)
	trainMSEHistory := make([]float64, maxCycles+1)
	trainMSEHistory[0] = computeMSE(rows, &initialW0, &initialW1)
	var testMSEHistory []float64
	if testRows != nil {
		testMSEHistory = make([]float64, maxCycles+1)
		testMSEHistory[0] = computeMSE(testRows, &initialW0, &initialW1)
	}

	fmt.Printf("\n--- Multi-Cycle Training: convergence detection enabled ---\n")
	if testRows != nil {
		fmt.Printf("[Cycle 0] Train MSE: %.6f  Test MSE: %.6f (baseline)\n", trainMSEHistory[0], testMSEHistory[0])
	} else {
		fmt.Printf("[Cycle 0] Initial MSE: %.6f (baseline)\n", trainMSEHistory[0])
	}

	// ─── CREATE P_W ONCE — PERSISTS ACROSS ALL CYCLES ──────────────────────
	pw0Reads := make(chan WeightReadRequest, 10)
	pw0Updates := make(chan WeightUpdateRequest, 10)
	pw1Reads := make(chan WeightReadRequest, 10)
	pw1Updates := make(chan WeightUpdateRequest, 10)

	go P_W_SplineWeightPlace(0, NewSplineWeights(5, 3), pw0Reads, pw0Updates)
	go P_W_SplineWeightPlace(1, NewSplineWeights(5, 3), pw1Reads, pw1Updates)

	// ─── MAIN TRAINING LOOP WITH CONVERGENCE DETECTION ────────────────────
	actualCycles := 0
	for cycle := 1; cycle <= maxCycles; cycle++ {
		// Run one forward+backward pass with fresh per-cycle channels/workers.
		err := runTrainingCycle(
			cycle, maxCycles, dataFilename, totalRows,
			pw0Reads, pw0Updates, pw1Reads, pw1Updates,
		)
		if err != nil {
			fmt.Printf("Engine Failed at cycle %d: %v\n", cycle, err)
			return
		}

		// Read current weight snapshots from P_W (which survived the cycle).
		pwInbox := make(chan *SplineWeights, 1)
		pw0Reads <- WeightReadRequest{ReplyTo: pwInbox}
		cycleW0 := <-pwInbox
		pw1Reads <- WeightReadRequest{ReplyTo: pwInbox}
		cycleW1 := <-pwInbox

		// Compute MSE with current weights on full dataset.
		trainMSE := computeMSE(rows, cycleW0, cycleW1)
		trainMSEHistory[cycle] = trainMSE
		var testMSE float64
		if testRows != nil {
			testMSE = computeMSE(testRows, cycleW0, cycleW1)
			testMSEHistory[cycle] = testMSE
		}
		actualCycles = cycle

		// Compute reduction percentage vs previous cycle.
		prevMSE := trainMSEHistory[cycle-1]
		var reduction float64
		if prevMSE > 0 {
			reduction = (prevMSE - trainMSE) / prevMSE * 100
		}

		// Print per-cycle result.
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

		// ─── CONVERGENCE CHECK (after printing MSE for this cycle) ─────────
		if cycle >= minCycles {
			improvement := (prevMSE - trainMSE) / prevMSE
			if improvement < convergenceEps {
				fmt.Printf("\n[Converged at cycle %d] Improvement %.6f fell below threshold %.6f\n",
					cycle, improvement, convergenceEps)
				break
			}
		}

		// ─── MAX CYCLES SAFETY CHECK ────────────────────────────────────
		if cycle >= maxCycles {
			fmt.Printf("\n[Max cycles reached] Stopped at cycle %d\n", maxCycles)
			break
		}
	}

	// ─── FINAL SUMMARY AND SHUTDOWN ───────────────────────────────────────
	fmt.Println("\n--- Final MSE History ---")
	if testRows != nil {
		fmt.Printf("Cycle 0 (initial):   Train MSE: %.6f  Test MSE: %.6f\n", trainMSEHistory[0], testMSEHistory[0])
		for cycle := 1; cycle <= actualCycles; cycle++ {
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
			reduction := (trainMSEHistory[cycle-1] - trainMSEHistory[cycle]) / trainMSEHistory[cycle-1] * 100
			fmt.Printf("Cycle %d:             %.6f  (%.2f%% improvement)\n",
				cycle, trainMSEHistory[cycle], reduction)
		}

		totalReduction := (trainMSEHistory[0] - trainMSEHistory[actualCycles]) / trainMSEHistory[0] * 100
		fmt.Printf("\nTotal reduction over %d cycles: %.2f%%\n", actualCycles, totalReduction)
	}

	// Close P_W channels to shut down weight place goroutines.
	close(pw0Reads)
	close(pw0Updates)
	close(pw1Reads)
	close(pw1Updates)

	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}

// ─── PER-CYCLE TRAINING ORCHESTRATION ──────────────────────────────────────

// runTrainingCycle orchestrates one complete forward+backward training pass.
// It creates fresh per-cycle channels and workers, but reuses the persistent P_W.
func runTrainingCycle(
	cycle, numCycles int,
	dataFilename string,
	totalRows int,
	pw0Reads chan WeightReadRequest,
	pw0Updates chan WeightUpdateRequest,
	pw1Reads chan WeightReadRequest,
	pw1Updates chan WeightUpdateRequest,
) error {
	// ─── INGESTION LAYER ──────────────────────────────────────────────────
	s1Ingress := make(chan RawData, 10)
	s1Requests := make(chan RawTokenRequest, 10)
	go P1_RawDataPlace(s1Ingress, s1Requests)

	err := T1_LoadCSVTransition(dataFilename, s1Ingress)
	if err != nil {
		return fmt.Errorf("T1 failed: %w", err)
	}
	close(s1Ingress)

	// ─── STAGING LAYER ────────────────────────────────────────────────────
	s2Ingress := make(chan Envelope, 10)
	s2Requests := make(chan TokenRequest, 10)
	go P2_SmartPlace(s2Ingress, s2Requests)

	// ─── FEATURE VAULTS (S3) ──────────────────────────────────────────────
	s3_0_Ingress := make(chan Envelope, 10)
	s3_0_Requests := make(chan TokenRequest, 10)
	go S3_FeaturePlace(0, s3_0_Ingress, s3_0_Requests)

	s3_1_Ingress := make(chan Envelope, 10)
	s3_1_Requests := make(chan TokenRequest, 10)
	go S3_FeaturePlace(1, s3_1_Ingress, s3_1_Requests)

	s3Ingresses := []chan<- Envelope{s3_0_Ingress, s3_1_Ingress}

	// ─── TEST DATA VAULT (S10) ────────────────────────────────────────────
	s10Ingress := make(chan Envelope, 10)
	s10Requests := make(chan TokenRequest, 10)
	go S10_TestDataPlace(s10Ingress, s10Requests)

	// ─── B-SPLINE TRANSITIONS (T4) ────────────────────────────────────────
	t4_0 := NewBSplineTransition(0, 5, 3)
	t4_1 := NewBSplineTransition(1, 5, 3)

	// ─── AGGREGATION PLACE (P4) ───────────────────────────────────────────
	p4Ingress := make(chan Envelope, 10)
	p4Requests := make(chan AggregatedTokenRequest, 10)
	go P4_AggregationPlace(p4Ingress, p4Requests, 2)

	// ─── LOSS PLACE (P_Loss) ──────────────────────────────────────────────
	pLossIngress := make(chan ErrorToken, 10)
	pLossRequests := make(chan ErrorRequest, 10)
	go P_Loss_LossPlace(pLossIngress, pLossRequests)

	// ─── BACKPROP TRANSITIONS (T6) ────────────────────────────────────────
	t6_0 := NewBackpropTransition(0, 0.001, 5, 3)
	t6_1 := NewBackpropTransition(1, 0.001, 5, 3)

	// ─── START ALL WORKERS ────────────────────────────────────────────────
	var wg sync.WaitGroup

	wg.Add(4)
	go T2_StamperTransition(s1Requests, s2Ingress, &wg)
	go T3_SplitterTransition(s2Requests, s3Ingresses, s10Ingress, totalRows, &wg)
	go t4_0.Run(s3_0_Requests, pw0Reads, p4Ingress, totalRows, &wg)
	go t4_1.Run(s3_1_Requests, pw1Reads, p4Ingress, totalRows, &wg)

	wg.Add(1)
	go T5_SumTransition(p4Requests, pLossIngress, totalRows, &wg)

	wg.Add(2)
	go t6_0.Run(pLossRequests, s10Requests, pw0Reads, pw0Updates, totalRows, &wg)
	go t6_1.Run(pLossRequests, s10Requests, pw1Reads, pw1Updates, totalRows, &wg)

	// Wait for all workers to complete this cycle.
	wg.Wait()

	// ─── CLEANUP PER-CYCLE CHANNELS ───────────────────────────────────────
	close(s2Ingress)
	close(s3_0_Ingress)
	close(s3_1_Ingress)
	close(s10Ingress)
	close(p4Ingress)
	close(pLossIngress)
	time.Sleep(50 * time.Millisecond)

	return nil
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

// computeMSE evaluates the KAN on every row and returns the mean squared error.
// Works for any number of rows and any weight snapshot.
func computeMSE(rows []csvRow, w0, w1 *SplineWeights) float64 {
	if len(rows) == 0 {
		return 0
	}
	sum := 0.0
	for _, row := range rows {
		phi0 := EvaluateSpline(row.X[0], w0.Weights, w0.Grid, w0.Order)
		phi1 := EvaluateSpline(row.X[1], w1.Weights, w1.Grid, w1.Order)
		pred := phi0 + phi1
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
func abs(x float64) float64 {
	return math.Abs(x)
}
