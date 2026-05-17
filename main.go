package main

import (
	"fmt"
	"sync"
	"time"
)

func main() {
	fmt.Println("=== Booting KAN CPN Engine ===")

	// ---------------------------------------------------------
	// 1. INGESTION LAYER (S1 & T1)
	// ---------------------------------------------------------
	// Create the communication wires for S1
	s1Ingress := make(chan RawData, 10)
	s1Requests := make(chan RawTokenRequest, 10)

	// Start S1 as an active background Goroutine
	go P1_RawDataPlace(s1Ingress, s1Requests)

	// Start T1 (The CSV Loader) in the main thread.
	// Since we know our dummy data.csv has exactly 3 rows, we set totalRows.
	const totalRows = 3
	err := T1_LoadCSVTransition("data.csv", s1Ingress)
	if err != nil {
		fmt.Printf("Engine Failed: %v\n", err)
		return
	}

	// T1 is finished reading the file, so we close its ingress pipe.
	// This tells the S1 Goroutine that no more data will ever arrive.
	close(s1Ingress)

	// ---------------------------------------------------------
	// 2. STAGING LAYER (S2)
	// ---------------------------------------------------------
	// Create the wires for S2 (The vault that holds Envelopes with TraceIDs)
	s2Ingress := make(chan Envelope, 10)
	s2Requests := make(chan TokenRequest, 10)

	// Start S2 as an active background Goroutine
	go P2_SmartPlace(s2Ingress, s2Requests)

	// ---------------------------------------------------------
	// 3. SPLIT FEATURE VAULTS (S3 - X1 and X2)
	// ---------------------------------------------------------
	// Setup the vault for the first feature (X1)
	s3_0_Ingress := make(chan Envelope, 10)
	s3_0_Requests := make(chan TokenRequest, 10)
	go S3_FeaturePlace(0, s3_0_Ingress, s3_0_Requests) // Spawns the Actor for X1

	// Setup the vault for the second feature (X2)
	s3_1_Ingress := make(chan Envelope, 10)
	s3_1_Requests := make(chan TokenRequest, 10)
	go S3_FeaturePlace(1, s3_1_Ingress, s3_1_Requests) // Spawns the Actor for X2

	// Package the feature ingresses into a slice so T3 can easily loop over them
	s3Ingresses := []chan<- Envelope{s3_0_Ingress, s3_1_Ingress}

	// ---------------------------------------------------------
	// 4. TEST DATA VAULT (S10)
	// ---------------------------------------------------------
	// Setup the vault for the completely unmodified original vector
	s10Ingress := make(chan Envelope, 10)
	s10Requests := make(chan TokenRequest, 10)
	go S10_TestDataPlace(s10Ingress, s10Requests) // Spawns the Actor for original data

	// ---------------------------------------------------------
	// 5. START THE WORKERS (T2 & T3)
	// ---------------------------------------------------------
	var wg sync.WaitGroup
	wg.Add(2) // We are tracking two background workers (T2 and T3)

	// Start T2 (The Stamper) - Pulls from S1, pushes to S2
	go T2_StamperTransition(s1Requests, s2Ingress, &wg)

	// Start T3 (The Splitter) - Pulls from S2, splits to S3 arrays AND pushes original to S10
	go T3_SplitterTransition(s2Requests, s3Ingresses, s10Ingress, totalRows, &wg)

	// ---------------------------------------------------------
	// 6. WAIT AND CLEANUP
	// ---------------------------------------------------------
	// The main function pauses here until T2 and T3 call wg.Done()
	wg.Wait()

	// Close upstream ingresses so the Smart Place Actors know no more data is coming
	close(s2Ingress)
	close(s3_0_Ingress)
	close(s3_1_Ingress)
	close(s10Ingress)

	// Give the Smart Places a fraction of a second to finish locking the final tokens
	time.Sleep(50 * time.Millisecond)

	// ---------------------------------------------------------
	// 7. VERIFICATION (Simulate Downstream B-Splines)
	// ---------------------------------------------------------
	fmt.Println("\n--- Testing Destination Vaults (Simulating downstream B-Splines) ---")

	// Create a private inbox to receive the answers
	myInbox := make(chan *Envelope)
	testTraceID := uint64(2) // Let's try to extract TraceID #2

	// Consume X1 from S3_0
	s3_0_Requests <- TokenRequest{TraceID: testTraceID, PeekOnly: false, ReplyTo: myInbox}
	tokenX1 := <-myInbox
	if tokenX1 != nil {
		fmt.Printf("<- SUCCESS! Extracted X1 from S3_0: %v\n", tokenX1.X)
	}

	// Consume X2 from S3_1
	s3_1_Requests <- TokenRequest{TraceID: testTraceID, PeekOnly: false, ReplyTo: myInbox}
	tokenX2 := <-myInbox
	if tokenX2 != nil {
		fmt.Printf("<- SUCCESS! Extracted X2 from S3_1: %v\n", tokenX2.X)
	}

	// Consume Original from S10
	s10Requests <- TokenRequest{TraceID: testTraceID, PeekOnly: false, ReplyTo: myInbox}
	tokenOrig := <-myInbox
	if tokenOrig != nil {
		fmt.Printf("<- SUCCESS! Extracted Original Data from S10: X:%v, Y:%v\n", tokenOrig.X, tokenOrig.Y)
	}

	fmt.Println("\n=== Engine Shutdown Cleanly ===")
}
