package main

import (
	"fmt"
	"time"
)

func main() {
	fmt.Println("=== Booting KAN CPN Engine ===")

	// 1. Create the communication wires (channels) for S1
	// s1Ingress is the pipe where T1 blindly pushes new raw tokens IN.
	s1Ingress := make(chan RawData, 10)

	// s1Requests is the pipe where downstream transitions (like T2) will ask S1 for data OUT.
	s1Requests := make(chan RawTokenRequest, 10)

	// 2. Start S1 (The Raw Data Place) as a background Goroutine!
	// It will sit in the background listening to the two wires we just created.
	go S1_RawDataPlace(s1Ingress, s1Requests)

	// Give S1 a tiny fraction of a second to boot up before we blast data at it
	time.Sleep(10 * time.Millisecond)

	// 3. Start T1 (The CSV Loader) in the main thread
	// We pass the s1Ingress wire into T1 so it knows where to deposit the data.
	// Because we don't put 'go' in front of this, the program will pause here
	// until T1 finishes reading the entire CSV file.
	err := T1_LoadCSVTransition("data.csv", s1Ingress)
	if err != nil {
		fmt.Printf("Engine Failed: %v\n", err)
		return
	}

	// 4. Test the S1 Actor (Pretending to be T2)
	// Since we haven't built the T2 Stamper yet, let's pretend to be it
	// just to prove S1 is actively guarding our data!
	fmt.Println("\n--- Testing S1 Vault (Simulating T2) ---")

	// Create a private inbox for S1 to send the answers back to us
	myInbox := make(chan *RawData)

	// Send a letter to S1 asking for the first available token
	fmt.Println("-> Asking S1 for the first token...")
	s1Requests <- RawTokenRequest{ReplyTo: myInbox}
	firstToken := <-myInbox // Wait for S1 to reply
	if firstToken != nil {
		fmt.Printf("<- Success! Extracted from S1 Vault: X=%v, Y=%v\n", firstToken.X, firstToken.Y)
	}

	// Send another letter to S1 asking for the next token
	fmt.Println("-> Asking S1 for the second token...")
	s1Requests <- RawTokenRequest{ReplyTo: myInbox}
	secondToken := <-myInbox // Wait for S1 to reply
	if secondToken != nil {
		fmt.Printf("<- Success! Extracted from S1 Vault: X=%v, Y=%v\n", secondToken.X, secondToken.Y)
	}

	// 5. Clean up
	// Closing the ingress tells S1 that T1 is completely done and no more data is coming.
	close(s1Ingress)

	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}
