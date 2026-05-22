package main

import (
	"encoding/csv" // Go's built-in tool for reading comma-separated values
	"fmt"          // For printing to the console
	"io"           // Provides basic interfaces like EOF (End of File)
	"os"           // Allows us to interact with the operating system (like opening files)
	"strconv"      // Allows us to convert strings (text) into floats (numbers)
)

// T1_LoadCSVTransition is our starting node.
// It acts as the "Source" of our Petri Net.
// Notice the output arc: `outPlace chan<- RawData`. 
// The arrow points IN to the channel, meaning this function can ONLY push data out.
func T1_LoadCSVTransition(filename string, outPlace chan<- RawData) error {
	
	// Educational Comment for Beginner Go Programmers:
	// Use the logf helper function to gate file loading prints.
	logf("[T1: CSV Source] Opening file: %s\n", filename)


	// 1. Open the file
	// os.Open returns a pointer to the file, and an error if it fails (e.g., file doesn't exist)
	file, err := os.Open(filename)
	if err != nil {
		return fmt.Errorf("failed to open CSV file: %w", err)
	}
	
	// 2. The 'defer' keyword
	// This is a magic Go keyword. It tells Go: "Right before this function finishes 
	// and exits, no matter what happens, please close this file so we don't leak memory."
	defer file.Close()

	// 3. Create the CSV Reader
	reader := csv.NewReader(file)

	// Educational Comment for Beginner Go Programmers:
	// We use `logln` here to ensure ingestion status logging is conditional.
	logln("[T1: CSV Source] Beginning data ingestion...")

	rowCount := 0

	// 4. The Infinite Loop (Line-by-Line processing)
	// We use an infinite loop to read one line at a time. This is why Go is so fast and 
	// efficient. Even if the CSV has a million rows, Go only holds one row in memory at a time!
	for {
		// Read one line from the CSV. It returns a slice of strings (text).
		record, err := reader.Read()
		
		// Check if we hit the End Of File (EOF)
		if err == io.EOF {
			break // We are done! Break out of the infinite loop.
		}
		
		// If it's a different kind of error (like a corrupted line), return it
		if err != nil {
			return fmt.Errorf("error reading CSV line %d: %w", rowCount, err)
		}

		// Skip empty lines just in case
		if len(record) == 0 {
			continue
		}

		// 5. Build our X and Y slices
		var xVector []float64
		var yVector []float64

		// Loop through every column in this specific row
		for colIndex, stringValue := range record {
			
			// Convert the text (e.g., "0.1") into a float64 math number
			floatValue, err := strconv.ParseFloat(stringValue, 64)
			if err != nil {
				return fmt.Errorf("invalid number '%s' on row %d", stringValue, rowCount)
			}

			// 6. Dynamic Routing: Is this X data or Y data?
			// If this is the VERY LAST column, it is our target (Y)
			if colIndex == len(record)-1 {
				yVector = append(yVector, floatValue)
			} else {
				// Otherwise, it is an input feature (X)
				xVector = append(xVector, floatValue)
			}
		}

		// 7. Construct the Token
		rawToken := RawData{
			X: xVector,
			Y: yVector,
		}

		// 8. Push the Token into the Petri Net (Output Arc)
		// This mathematically moves the token into the S0 Place.
		outPlace <- rawToken
		rowCount++
	}

	// Educational Comment for Beginner Go Programmers:
	// logf avoids printing this summary print in non-verbose mode.
	logf("[T1: CSV Source] Ingestion complete. Loaded %d rows.\n", rowCount)

	return nil
}