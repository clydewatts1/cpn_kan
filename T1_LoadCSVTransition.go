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
//   filename       — path to the CSV file.
//   batchSize      — maximum number of CSV rows per batch token.
//   targetColIndex — index of the column containing the target (Y) value. If -1, defaults to the last column.
//   outPlace       — write-only channel to send KanBatch tokens.
//
// Return value:
//   error — non-nil if file reading or record parsing fails.
//
// Flush Rule (Time-Triggered Buffer):
//   The batch is flushed to outPlace when EITHER condition is met first:
//     A. The batch accumulates batchSize rows (capacity flush).
//     B. A 5-millisecond timer fires (time-triggered flush).
//   After every flush the buffer is reset and a new timer is armed.
//   This prevents a partial final batch from being held indefinitely when
//   the CSV has a row count that is not a multiple of batchSize.
func T1_LoadCSVTransition(filename string, batchSize int, targetColIndex int, outPlace chan<- KanBatch) error {

	logf("[T1: CSV Source] Opening file: %s (batchSize=%d, targetColIndex=%d)\n", filename, batchSize, targetColIndex)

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
	// We pre-allocate the slices inside KanBatch to batchSize so that append() inside the
	// loop does not need to grow/copy the slice on every iteration.
	currentBatch := &KanBatch{
		X:          make([][]float64, 0, batchSize),
		Y:          make([]float64, 0, batchSize),
		BatchCount: 0,
	}

	// ── Flush helper ─────────────────────────────────────────────────────────
	// flushBatch packages the current buffer into a KanBatch and sends it
	// to outPlace, then allocates a completely new KanBatch to prevent data races.
	//
	// IMMUTABILITY: We dereference and send currentBatch directly. Once sent
	// we must NOT reuse those slice headers — we allocate fresh slices so the
	// receiver owns the data exclusively.
	//
	// BEGINNER GO NOTE: currentBatch is a pointer to a KanBatch struct.
	// When we send *currentBatch, the outer struct fields (including slice descriptors)
	// are copied. However, the slices themselves point to the same underlying array memory.
	// If we were to continue appending to or editing the same slices after sending,
	// the downstream receiver reading them would experience a data race.
	// Thus, we re-allocate a brand new KanBatch immediately after flushing.
	flushBatch := func() {
		if currentBatch.BatchCount == 0 {
			return // nothing to flush — don't send empty batches
		}

		logf("[T1: CSV Source] Flushing batch of %d rows to output channel.\n", currentBatch.BatchCount)

		// Send the KanBatch by value.
		outPlace <- *currentBatch

		// CRITICAL: Allocate a completely new KanBatch immediately after flushing.
		// The old slices now belong to the receiver goroutine.
		currentBatch = &KanBatch{
			X:          make([][]float64, 0, batchSize),
			Y:          make([]float64, 0, batchSize),
			BatchCount: 0,
		}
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

		// ── Determine Y Target Column ─────────────────────────────────────────
		// If targetColIndex is -1, we default to the last column.
		yCol := targetColIndex
		if yCol == -1 {
			yCol = len(record) - 1
		}
		if yCol < 0 || yCol >= len(record) {
			return fmt.Errorf("T1_LoadCSVTransition: target column index %d out of bounds for row %d of length %d",
				targetColIndex, rowCount+1, len(record))
		}

		// ── Parse row into X and Y vectors ────────────────────────────────────
		xVec := make([]float64, 0, len(record)-1)
		var yVal float64

		for colIdx, cell := range record {
			f, parseErr := strconv.ParseFloat(cell, 64)
			if parseErr != nil {
				return fmt.Errorf("T1_LoadCSVTransition: invalid number %q at row %d col %d: %w",
					cell, rowCount+1, colIdx+1, parseErr)
			}
			if colIdx == yCol {
				yVal = f
			} else {
				xVec = append(xVec, f)
			}
		}

		// ── Append to batch buffer ─────────────────────────────────────────────
		currentBatch.X = append(currentBatch.X, xVec)
		currentBatch.Y = append(currentBatch.Y, yVal)
		currentBatch.BatchCount++
		rowCount++

		// ── Flush decision: capacity OR timer ─────────────────────────────────
		// We use a non-blocking select (with a default clause) to check the timer
		// without blocking the read loop. If neither condition triggers, we
		// continue filling the buffer.
		if currentBatch.BatchCount >= batchSize {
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