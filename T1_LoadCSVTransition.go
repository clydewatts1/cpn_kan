package main

import (
	"bufio"
	"context"
	"encoding/csv"
	"fmt"
	"io"
	"log/slog"
	"os"
	"strconv"
	"sync/atomic"
	"time"
)

// T1LoadCSVTransition does X.
func T1LoadCSVTransition(
	ctx context.Context,
	filename string,
	batchSize int,
	targetColIndex int,
	ySize int,
	flushInterval time.Duration,
	out chan<- Token[ForwardPayload],
) error {
	if flushInterval <= 0 {
		flushInterval = 5 * time.Millisecond
	}

	var nextBatchID atomic.Uint64
	var nextTraceID atomic.Uint64

	if ySize <= 0 {
		ySize = 1
	}

	slog.Debug("T1 opening file", "file", filename, "batchSize", batchSize, "targetColIndex", targetColIndex, "ySize", ySize, "flushInterval", flushInterval)

	file, err := os.Open(filename)
	if err != nil {
		return fmt.Errorf("T1_LoadCSVTransition: failed to open CSV file %q: %w", filename, err)
	}
	defer func() { _ = file.Close() }()

	// Wrap the file in a 64KB buffer
	bufferedReader := bufio.NewReaderSize(file, 64*1024)

	//reader := csv.NewReader(file)
	reader := csv.NewReader(bufferedReader)

	xs := make([][]float64, 0, batchSize)
	ys := make([][]float64, 0, batchSize)

	flush := func() error {
		if len(ys) == 0 {
			return nil
		}

		ids := make([]uint64, len(ys))
		for i := range ids {
			ids[i] = nextTraceID.Add(1)
		}

		tok := Token[ForwardPayload]{
			BatchID:  nextBatchID.Add(1),
			TraceIDs: ids,
			Payload: ForwardPayload{
				X: xs,
				Y: ys,
			},
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case out <- tok:
			slog.Debug("T1 flushed batch", "batchID", tok.BatchID, "size", len(ids))
		}

		xs = make([][]float64, 0, batchSize)
		ys = make([][]float64, 0, batchSize)
		return nil
	}
	flushTimer := time.NewTimer(flushInterval)
	defer flushTimer.Stop()

	rowCount := 0

	for {
		if err := ctx.Err(); err != nil {
			return err
		}

		record, err := reader.Read()
		if err == io.EOF {
			if flushErr := flush(); flushErr != nil {
				return flushErr
			}
			break
		}
		if err != nil {
			return fmt.Errorf("T1_LoadCSVTransition: error reading row %d: %w", rowCount+1, err)
		}
		if len(record) == 0 {
			continue
		}

		yStart := targetColIndex
		if yStart == -1 {
			yStart = len(record) - ySize
		}
		if yStart < 0 || yStart+ySize > len(record) {
			return fmt.Errorf("T1_LoadCSVTransition: target column range [%d:%d) out of bounds for row %d of length %d",
				yStart, yStart+ySize, rowCount+1, len(record))
		}

		xVec := make([]float64, 0, len(record)-ySize)
		yVec := make([]float64, 0, ySize)
		for colIdx, cell := range record {
			f, parseErr := strconv.ParseFloat(cell, 64)
			if parseErr != nil {
				return fmt.Errorf("T1_LoadCSVTransition: invalid number %q at row %d col %d: %w",
					cell, rowCount+1, colIdx+1, parseErr)
			}
			if colIdx >= yStart && colIdx < yStart+ySize {
				yVec = append(yVec, f)
			} else {
				xVec = append(xVec, f)
			}
		}

		xs = append(xs, xVec)
		ys = append(ys, yVec)
		rowCount++

		if len(ys) >= batchSize {
			if flushErr := flush(); flushErr != nil {
				return flushErr
			}
			if !flushTimer.Stop() {
				select {
				case <-flushTimer.C:
				default:
				}
			}
			flushTimer.Reset(flushInterval)
		} else {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-flushTimer.C:
				if flushErr := flush(); flushErr != nil {
					return flushErr
				}
				flushTimer.Reset(flushInterval)
			default:
				// no-op
			}
		}
	}

	slog.Debug("T1 ingestion complete", "rows", rowCount, "batchSize", batchSize)

	return nil
}
