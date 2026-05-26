package main

// T1_LoadCSVTransition.go — Batched CSV Ingestion Source
//
// This is the entry point of the Petri Net — the source that feeds raw data
// into the engine. It has been refactored from scalar (one RawData per channel
// send) to micro-batched (one KanBatch per channel send), reducing P1 channel
// round-trips from N to N/batchSize.
//
// WHAT CHANGED vs the previous implementation:
//   Before: one channel send per CSV row  → N sends for N rows
//   After:  one channel send per batch    → ceil(N/batchSize) sends for N rows
//
// WHAT DID NOT CHANGE:
//   The CSV parsing logic is identical.
//   The error handling pattern is identical.
//   The output channel is still write-only (chan<-) — T1 never reads from it.
//
// BEGINNER GO NOTE: The outPlace parameter type changed from
//   chan<- RawData          (scalar, concrete)
// to
//   chan<- DataEnvelope[KanBatch]  (batched, generic)
// The arrow (<-) after chan means this function can ONLY push into the channel,
// never read from it. This enforces the directional arc of the Petri Net at
// compile time.

import (
	"encoding/csv" // Go's built-in CSV reader
	"fmt"          // fmt.Errorf for error wrapping
	"io"           // io.EOF for end-of-file detection
	"os"           // os.Open for file access
	"strconv"      // strconv.ParseFloat for string-to-float conversion
	"time"         // time.After for the flush timer
)

// T1_LoadCSVTransition reads a CSV file and emits KanBatch tokens.
//
// Parameters:
//   filename  — path to the CSV file; the last column is treated as Y (target),
//               all preceding columns are treated as X (input features).
//   batchSize — maximum number of CSV rows per batch token. Tune this to balance
//               channel throughput (higher = fewer sends) vs latency (lower = faster
//               first token delivery). 256 is a reasonable default.
//   outPlace  — write-only channel into P1 (a *DataPlace[KanBatch]).
//               T1 pushes DataEnvelope[KanBatch] tokens here; it never reads.
//
// Return value:
//   error — non-nil if the file cannot be opened or a row cannot be parsed.
//           A nil error means all rows were successfully ingested and flushed.
//
// Flush Rule (Time-Triggered Buffer):
//   The batch is flushed to outPlace when EITHER condition is met first:
//     A. The batch accumulates batchSize rows (capacity flush).
//     B. A 5-millisecond timer fires (time-triggered flush).
//   After every flush the buffer is reset and a new timer is armed.
//   This prevents a partial final batch from being held indefinitely when
//   the CSV has a row count that is not a multiple of batchSize.
func T1_LoadCSVTransition(filename string, batchSize int, outPlace chan<- DataEnvelope[KanBatch]) error {

	logf("[T1: CSV Source] Opening file: %s (batchSize=%d)\n", filename, batchSize)

	// ── Open the CSV file ────────────────────────────────────────────────────
	// os.Open returns a file handle and an error. We must check the error before
	// using the handle. If the file doesn't exist, we return immediately.
	file, err := os.Open(filename)
	if err != nil {
		return fmt.Errorf("T1_LoadCSVTransition: failed to open CSV file %q: %w", filename, err)
	}
	// defer schedules file.Close() to run when this function returns, no matter
	// what path is taken (normal return, early return on error, panic).
	// This prevents file descriptor leaks.
	defer file.Close()

	reader := csv.NewReader(file)

	logln("[T1: CSV Source] Beginning batched data ingestion...")

	// ── Batch buffer ─────────────────────────────────────────────────────────
	// We pre-allocate the outer slice to batchSize so that append() inside the
	// loop does not need to grow/copy the slice on every iteration.
	// The inner slices (X[i]) are allocated per-row by the parser below.
	batchX := make([][]float64, 0, batchSize)
	batchY := make([]float64, 0, batchSize)

	// ── Flush helper ─────────────────────────────────────────────────────────
	// flushBatch packages the current buffer into a DataEnvelope[KanBatch] and
	// sends it to outPlace, then resets the buffer slices.
	//
	// IMMUTABILITY: We capture batchX and batchY directly into the KanBatch
	// payload. Once sent we must NOT reuse those slice headers — we allocate
	// fresh slices so the receiver owns the data exclusively.
	//
	// BEGINNER GO NOTE: This is a closure — a function defined inside another
	// function that captures the outer variables (batchX, batchY) by reference.
	// We use a pointer to the outer slice headers so the closure can reset them.
	flushBatch := func() {
		if len(batchX) == 0 {
			return // nothing to flush — don't send empty batches
		}

		// Build the batch token. The batch owns these slices from this point on.
		batch := KanBatch{
			X:          batchX,
			Y:          batchY,
			BatchCount: len(batchX),
		}

		logf("[T1: CSV Source] Flushing batch of %d rows to P1.\n", batch.BatchCount)

		// Send the DataEnvelope. TraceID 0 here means "unassigned" —
		// T2_StamperTransition will assign per-sample TraceIDs on fan-out.
		outPlace <- DataEnvelope[KanBatch]{
			TraceID:  0,
			Priority: 0,
			Payload:  batch,
		}

		// CRITICAL: Allocate fresh slices AFTER the send.
		// The old slice headers now belong to the receiver goroutine.
		// Re-using them would cause a data race if the receiver reads
		// the slice concurrently while T1 is still writing to it.
		batchX = make([][]float64, 0, batchSize)
		batchY = make([]float64, 0, batchSize)
	}

	// ── Time-triggered flush timer ───────────────────────────────────────────
	// time.After returns a channel that receives one value after the duration.
	// We arm it before the loop and re-arm it after every flush.
	//
	// BEGINNER GO NOTE: time.After(d) is syntactic sugar for a channel-based
	// timer. We use it inside a select so the loop can react to EITHER a new
	// CSV row being ready OR the timer firing — whichever happens first.
	flushTimer := time.After(5 * time.Millisecond)

	rowCount := 0

	// ── Main ingestion loop ───────────────────────────────────────────────────
	for {
		// Read one CSV row. reader.Read() is blocking and returns only when a
		// full row is available in the underlying file buffer.
		record, err := reader.Read()

		if err == io.EOF {
			// End of file reached — flush whatever is in the buffer, then stop.
			flushBatch()
			break
		}
		if err != nil {
			return fmt.Errorf("T1_LoadCSVTransition: error reading row %d: %w", rowCount+1, err)
		}
		if len(record) == 0 {
			continue // skip blank lines
		}

		// ── Parse row into X and Y vectors ────────────────────────────────────
		// The last column is the target (Y); all preceding columns are features (X).
		xVec := make([]float64, 0, len(record)-1)
		var yVal float64

		for colIdx, cell := range record {
			f, parseErr := strconv.ParseFloat(cell, 64)
			if parseErr != nil {
				return fmt.Errorf("T1_LoadCSVTransition: invalid number %q at row %d col %d: %w",
					cell, rowCount+1, colIdx+1, parseErr)
			}
			if colIdx == len(record)-1 {
				yVal = f
			} else {
				xVec = append(xVec, f)
			}
		}

		// ── Append to batch buffer ─────────────────────────────────────────────
		batchX = append(batchX, xVec)
		batchY = append(batchY, yVal)
		rowCount++

		// ── Flush decision: capacity OR timer ─────────────────────────────────
		// We use a non-blocking select (with a default clause) to check the timer
		// without blocking the read loop. If neither condition triggers, we
		// continue filling the buffer.
		if len(batchX) >= batchSize {
			// Condition A: buffer is full — flush immediately.
			flushBatch()
			flushTimer = time.After(5 * time.Millisecond) // re-arm timer
		} else {
			// Condition B: check the timer without blocking.
			select {
			case <-flushTimer:
				flushBatch()
				flushTimer = time.After(5 * time.Millisecond) // re-arm timer
			default:
				// Timer hasn't fired yet — keep filling the buffer.
			}
		}
	}

	logf("[T1: CSV Source] Ingestion complete. Loaded %d rows in batches of up to %d.\n",
		rowCount, batchSize)

	return nil
}