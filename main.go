package main

import (
	"fmt"
	"sync"
	"time"
)

// --- 1. Data Structures ---

// Envelope is our mathematical payload.
type Envelope struct {
	TraceID uint64    // The unique ID tying this vector to a specific signal.
	X       []float64 // The continuous mathematical features (vector).
	Y       []float64 // The target values.
}

// TokenRequest is the "message" a Transition sends to a Smart Place.
type TokenRequest struct {
	TraceID  uint64 // The ID the transition is looking for.
	PeekOnly bool   // True = "Just looking". False = "I am taking it!".

	// ReplyTo is a private channel created by the Transition.
	// The Place will use this to send the answer back.
	// We use a pointer (*Envelope) so the Place can send 'nil' if it doesn't have the token.
	ReplyTo chan *Envelope
}

// --- 2. The Smart Place (Actor Model) ---

// SmartPlace is an active Goroutine managing its own state.
// 'ingress' is where new vectors arrive from the outside world.
// 'requests' is where downstream Transitions ask for vectors.
func SmartPlace(placeName string, ingress <-chan Envelope, requests <-chan TokenRequest) {
	// This map is the "Secure Vault". Only this goroutine can touch it!
	storage := make(map[uint64]Envelope)

	fmt.Printf("[%s] Online and ready.\n", placeName)

	// The infinite loop keeps the Place active forever.
	for {
		// 'select' lets the Place listen to both channels simultaneously.
		select {

		// SCENARIO A: A new vector arrives to be stored.
		case newToken := <-ingress:
			storage[newToken.TraceID] = newToken
			fmt.Printf("[%s] Stored Vector TraceID: %d\n", placeName, newToken.TraceID)

		// SCENARIO B: A Transition is asking a question.
		case req := <-requests:
			// Check if the vault has the requested TraceID
			token, exists := storage[req.TraceID]

			if !exists {
				// We don't have it. Send a 'nil' response back.
				req.ReplyTo <- nil
				continue // Go back to the start of the loop
			}

			// We DO have it! Check if they just want to peek.
			if req.PeekOnly {
				// Send a copy, but KEEP it in the vault.
				copyToken := token
				req.ReplyTo <- &copyToken
				// fmt.Printf("[%s] Peek request for ID: %d granted.\n", placeName, req.TraceID)
			} else {
				// They are executing! Send it and DELETE it from the vault.
				req.ReplyTo <- &token
				delete(storage, req.TraceID)
				fmt.Printf("[%s] Consume request for ID: %d granted. Token removed from vault.\n", placeName, req.TraceID)
			}
		}
	}
}

// --- 3. The Transition ---

// KANTransition represents an active mathematical interaction.
// It asks the Place for data, and if it has it, it consumes it.
func KANTransition(transitionName string, placeRequests chan<- TokenRequest, targetID uint64, wg *sync.WaitGroup) {
	defer wg.Done() // Tell main() we are finished when this function exits

	// Step 1: Create a private inbox so the Place can answer us.
	myInbox := make(chan *Envelope)

	fmt.Printf("[%s] PHASE 1: Peeking for TraceID: %d...\n", transitionName, targetID)

	// Send the PEEK request
	placeRequests <- TokenRequest{
		TraceID:  targetID,
		PeekOnly: true, // We are just looking!
		ReplyTo:  myInbox,
	}

	// Wait for the Place to reply
	answer := <-myInbox

	// Evaluate the answer
	if answer == nil {
		fmt.Printf("[%s] Missing preconditions. Backing off.\n", transitionName)
		return // In a real system, we would loop and try again later. For now, we just exit.
	}

	fmt.Printf("[%s] Peek successful! Found vector: %v. Proceeding to Phase 2.\n", transitionName, answer.X)

	// Step 2: CONSUME the data (Phase 2 Commit)
	fmt.Printf("[%s] PHASE 2: Consuming TraceID: %d...\n", transitionName, targetID)
	placeRequests <- TokenRequest{
		TraceID:  targetID,
		PeekOnly: false, // We are taking it out of the vault!
		ReplyTo:  myInbox,
	}

	// Wait for the final token delivery
	finalToken := <-myInbox

	// Step 3: Execute Math (Interaction)
	fmt.Printf("[%s] Successfully extracted %v. Executing KAN math...\n", transitionName, finalToken.X)
}

// --- 4. Main Engine Wiring ---

func main() {
	fmt.Println("=== Booting KAN-PCM Engine ===")

	// 1. Create the channels for our Place
	ingressChannel := make(chan Envelope, 10)
	requestChannel := make(chan TokenRequest, 10)

	// 2. Start the Smart Place in the background
	go SmartPlace("Place_S1", ingressChannel, requestChannel)

	// Let the Place boot up
	time.Sleep(10 * time.Millisecond)

	// 3. Push a Vector into the network (simulating an upstream process)
	fmt.Println("[System] Injecting Vector ID: 42 into Place_S1...")
	ingressChannel <- Envelope{
		TraceID: 42,
		X:       []float64{3.14, 1.618},
		Y:       []float64{1.0},
	}

	// Give the Place a split second to store it in its internal map
	time.Sleep(10 * time.Millisecond)

	// 4. Start our Transition worker
	var wg sync.WaitGroup
	wg.Add(1)

	// We tell the Transition to look for TraceID 42
	go KANTransition("Transition_T1", requestChannel, 42, &wg)

	// Wait for the Transition to finish its work
	wg.Wait()

	fmt.Println("=== Engine Shutdown Cleanly ===")
}
