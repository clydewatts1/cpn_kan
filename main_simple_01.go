package main

// The import block brings in code from the Go standard library.
import (
	"fmt"         // Used for formatting strings and printing output to the console.
	"sync"        // Provides synchronization primitives (like WaitGroup) to help manage goroutines.
	"sync/atomic" // Provides low-level atomic memory operations. We use this to safely generate unique IDs across multiple goroutines.
	"time"        // Provides functionality for measuring and displaying time, and for pausing execution (Sleep).
)


// --- Color Sets (Data Structures) ---

// RawData is our initial payload.
// Since we are building a KAN, we know our data will always be floats.
// To support "vectors" (arrays of numbers of any length), we use Go slices
// of float64: []float64. This completely removes the need for complex Generics!
type RawData struct {
	X []float64 // Feature vector (can be any length)
	Y []float64 // Vector for the target
}

// Envelope represents our Enriched Token as it moves through the CPN.
// It inherits the float vectors from RawData.
type Envelope struct {
	TraceID uint64    // A unique identifier for tracking this token through the network.
	X       []float64 // Inherited feature vector
	Y       []float64 // Inherited target vector
}

// --- Transitions ---


// StamperTransition is our first CPN transition. It takes raw data and enriches it into an Envelope.
// Notice how much cleaner the function signature is without the generics!
func StamperTransition(inRaw <-chan RawData, outStaging chan<- Envelope, wg *sync.WaitGroup) {
	// defer wg.Done() is CRITICAL. 'defer' means "run this right before the function exits".
	// wg.Done() tells the WaitGroup (our concurrency manager) "I am finished with my work."
	// If we forget this, the main program might wait forever (a deadlock).
	defer wg.Done()

	// This is a local variable to keep track of IDs.
	var globalTraceID uint64 = 0

	// 'for raw := range inRaw' is a powerful Go concept.
	// This loop will continuously pull data from the 'inRaw' channel one piece at a time.
	// It will ONLY stop looping when the channel is explicitly closed by the sender.
	for raw := range inRaw {
		// atomic.AddUint64 safely adds 1 to our ID counter.
		// We use 'atomic' because if multiple transitions were running at the exact same time,
		// they might try to grab the same ID number. 'atomic' prevents that collision.
		newID := atomic.AddUint64(&globalTraceID, 1)


		// Create our new, enriched token (the Envelope)
		fatToken := Envelope{
			TraceID: newID,
			X:       raw.X,
			Y:       raw.Y,
		}

		// %v is a format verb in Go that safely prints slices (vectors) like [1.5 0.2].
		fmt.Printf("[Transition: Stamper] Ingested (X:%v, Y:%v) --> Stamped as ID:%d\n", raw.X, raw.Y, fatToken.TraceID)
		
		// Push the newly created token into the outgoing channel to move it to the next place.
		outStaging <- fatToken
	}
}

// --- Main Engine Wiring ---

func main() {
	fmt.Println("--- Igniting Ingress Pipeline ---")


	// Initial Petri Net (Go Channels)
	// The channels now strictly carry our float-vector structs.
	rawPlace := make(chan RawData, 10)
	stagingPlace := make(chan Envelope, 10)

	// WaitGroup helps us wait for goroutines to finish.
	// Without it, the main function would finish instantly and close the program
	// before our transition had a chance to do any work!
	var wg sync.WaitGroup
	
	// We add 1 to the WaitGroup to say "We are starting 1 background worker".
	wg.Add(1)

	// 'go' is the magic word in Go. It starts the function concurrently in the background.
	// Now the main program can keep running to the next line immediately.
	go StamperTransition(rawPlace, stagingPlace, &wg)


	fmt.Println("[System] Dropping raw data into Raw Place...")
	
	// Push data into the pipeline. 
	// Notice how we use []float64{...} to define our vectors!
	// This slice can hold 1 value (like a scalar) or 100 values (a large vector).
	rawPlace <- RawData{X: []float64{1.5, 0.2}, Y: []float64{2.0}}
	rawPlace <- RawData{X: []float64{7.3, 1.1}, Y: []float64{8.1}}
	rawPlace <- RawData{X: []float64{0.5, 0.1}, Y: []float64{0.9}}

	// We close the rawPlace channel.
	// This signals the 'for range' loop inside StamperTransition that no more data is coming.
	close(rawPlace)
	
	// We sleep for a tiny fraction of a second to give the background worker time to process.
	time.Sleep(50 * time.Millisecond)
	
	// Close the output channel.
	close(stagingPlace)

	fmt.Println("\n--- Checking Staging Place ---")
	// Now we act as the consumer, pulling the finished work out of the staging place.
	for token := range stagingPlace {
		fmt.Printf("[Place: Staging] Holding Envelope ID:%d | Payload: [X:%v, Y:%v]\n", token.TraceID, token.X, token.Y)
	}

	// WaitGroup blocks here until wg.Done() is called inside our Transition.
	// This ensures the program doesn't exit until all workers are finished.
	wg.Wait()
	fmt.Println("--- Pipeline Shutdown Cleanly ---")
}