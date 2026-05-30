package main

// core_structures_test.go — Phase 2: Concurrency & Message Passing Tests
//
// "Antigravity" methodology: prove each channel pipe works in isolation before
// wiring them together into a full training cycle.
//
// Every test here launches real goroutines that mock a Place (state manager)
// and drives them with channel messages exactly as a real Transition would.
// If a test hangs, the `time.After` guard reports a deadlock instead of
// freezing the entire test suite.
//
// The properties being tested here are CPN correctness properties:
//   1. TOKEN PRESERVATION  — a token sent into a Place must be exactly retrievable.
//   2. TWO-PHASE COMMIT    — Peek (phase 1) must not consume the token; only
//                            Consume (phase 2) removes it from the vault.
//   3. WEIGHT IMMUTABILITY — a Read must not modify state; an Update must
//                            atomically replace it and acknowledge.
//   4. NO DEADLOCK         — every channel interaction has a timeout guard.

import (
	"sync"
	"testing"
	"time"
)

// testTimeout is the maximum time any single channel interaction is allowed to
// take. In a healthy system this should complete in microseconds; 500ms is a
// generous allowance for a loaded CI machine. If exceeded, the test reports a
// deadlock rather than hanging forever.
const testTimeout = 500 * time.Millisecond

// ───────────────────────────────────────────────────────────────────────────
// HELPER: mockSmartPlace is a minimal goroutine that behaves like S2, S3, or
// any other "Smart Place" that supports the two-phase Peek/Consume protocol.
//
// It stores a single *Envelope in its vault and handles TokenRequest messages.
// The TokenRequest protocol is used by P_H_HiddenPlace and P_H_VaultPlace
// (the deeper-layer actor-based places). Real smart-place implementations
// are more complex; this mock isolates the protocol's behavioral contract
// for unit testing.
// ───────────────────────────────────────────────────────────────────────────
func mockSmartPlace(t *testing.T, token *Envelope, requests <-chan TokenRequest) {
	t.Helper()
	// vault holds the token. In a real Place this would be a map[TraceID]*Envelope.
	vault := map[uint64]*Envelope{token.TraceID: token}

	for req := range requests {
		stored, exists := vault[req.TraceID]
		if !exists {
			// No token for this TraceID — send nil back.
			req.ReplyTo <- nil
			continue
		}

		// Send a pointer to the stored token (both Peek and Consume return the value).
		req.ReplyTo <- stored

		// CPN TWO-PHASE COMMIT: only remove the token from the vault on Consume (Phase 2).
		// PeekOnly=true is Phase 1 — the Transition just checks the token exists.
		// PeekOnly=false is Phase 2 — the Transition commits to consuming it.
		if !req.PeekOnly {
			delete(vault, req.TraceID)
		}
	}
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 1: Two-Phase Commit Protocol (TokenRequest)
// ───────────────────────────────────────────────────────────────────────────

func TestTokenRequest_TwoPhaseCommit_PeekDoesNotConsume(t *testing.T) {
	t.Parallel()

	// This test verifies the fundamental CPN TWO-PHASE COMMIT invariant:
	//   After a Peek (PeekOnly=true), the token MUST still be in the vault.
	//   After a Consume (PeekOnly=false), the token MUST be gone.
	//
	// In the KAN-CPN network this is critical because multiple T7 backprop workers
	// may need to PEEK the same ErrorToken from P_Loss before any one of them
	// consumes it. If Peek accidentally consumed, subsequent workers would receive
	// nil and the gradient computation would silently drop to zero.

	requests := make(chan TokenRequest, 2) // buffered so we don't block the sender

	testEnvelope := &Envelope{
		TraceID:        42,
		FeatureIndices: []int{0},
		X:              []float64{0.7},
		Y:              []float64{1.4},
	}

	// Start the mock Place goroutine.
	go mockSmartPlace(t, testEnvelope, requests)

	// ── Phase 1: PEEK ──
	peekInbox := make(chan *Envelope, 1)
	requests <- TokenRequest{TraceID: 42, PeekOnly: true, ReplyTo: peekInbox}

	var peekResult *Envelope
	select {
	case peekResult = <-peekInbox:
		// Received a response — good.
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Phase 1 Peek timed out — mockSmartPlace did not respond")
	}

	if peekResult == nil {
		t.Fatal("Phase 1 Peek returned nil — token was not found in vault")
	}
	if peekResult.TraceID != 42 {
		t.Errorf("Phase 1 Peek returned wrong TraceID: got %d, want 42", peekResult.TraceID)
	}

	// ── Verify token is STILL in vault: send another Peek ──
	peekInbox2 := make(chan *Envelope, 1)
	requests <- TokenRequest{TraceID: 42, PeekOnly: true, ReplyTo: peekInbox2}

	var peekResult2 *Envelope
	select {
	case peekResult2 = <-peekInbox2:
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Second Peek timed out — token may have been incorrectly consumed by Phase 1")
	}

	if peekResult2 == nil {
		t.Fatal("TOKEN CONSUMED BY PEEK: second Peek returned nil — Peek must not consume the token")
	}

	// ── Phase 2: CONSUME ──
	consumeInbox := make(chan *Envelope, 1)
	requests <- TokenRequest{TraceID: 42, PeekOnly: false, ReplyTo: consumeInbox}

	var consumeResult *Envelope
	select {
	case consumeResult = <-consumeInbox:
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Phase 2 Consume timed out")
	}

	if consumeResult == nil {
		t.Fatal("Phase 2 Consume returned nil — token was not found after Peek confirmed it existed")
	}

	// ── Verify token is GONE after Consume ──
	missingInbox := make(chan *Envelope, 1)
	requests <- TokenRequest{TraceID: 42, PeekOnly: true, ReplyTo: missingInbox}

	var missingResult *Envelope
	select {
	case missingResult = <-missingInbox:
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Post-consume Peek timed out")
	}

	if missingResult != nil {
		t.Error("TOKEN NOT CONSUMED: Post-consume Peek returned a non-nil result — Phase 2 must remove the token")
	}

	close(requests)
}

func TestTokenRequest_MissingTraceID_ReturnsNil(t *testing.T) {
	t.Parallel()

	// A Transition may request a TraceID that hasn't arrived yet (race between
	// two concurrent T4 workers). The Place must return nil rather than blocking.
	// This is the "non-ready" branch of the two-phase protocol.
	//
	// CPN relevance: if the Place blocks instead of returning nil, the Transition
	// goroutine hangs forever, creating a deadlock that freezes a training cycle.

	requests := make(chan TokenRequest, 1)

	existingToken := &Envelope{TraceID: 1, X: []float64{0.5}, Y: []float64{1.0}}
	go mockSmartPlace(t, existingToken, requests)

	// Request TraceID 999 — which does NOT exist in the vault.
	inbox := make(chan *Envelope, 1)
	requests <- TokenRequest{TraceID: 999, PeekOnly: true, ReplyTo: inbox}

	select {
	case result := <-inbox:
		if result != nil {
			t.Errorf("Expected nil for missing TraceID 999, got %+v", result)
		}
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Place hung on missing TraceID instead of returning nil")
	}

	close(requests)
}

func TestTokenRequest_TableDriven_MultipleTraceIDs(t *testing.T) {
	t.Parallel()

	// Test the two-phase protocol for multiple TraceIDs in sequence.
	// Each sub-test is independent — a fresh mock Place is started for each.
	// This is the table-driven form of the commit test above.

	tests := []struct {
		name    string
		traceID uint64
		x       float64
		y       float64
	}{
		{"trace_id_1", 1, 0.1, 0.1},
		{"trace_id_2", 2, 0.5, 0.25},
		{"trace_id_100", 100, 0.9, 0.81},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			requests := make(chan TokenRequest, 4)
			token := &Envelope{
				TraceID:        tc.traceID,
				FeatureIndices: []int{0},
				X:              []float64{tc.x},
				Y:              []float64{tc.y},
			}
			go mockSmartPlace(t, token, requests)

			// Phase 1: Peek
			peekBox := make(chan *Envelope, 1)
			requests <- TokenRequest{TraceID: tc.traceID, PeekOnly: true, ReplyTo: peekBox}
			select {
			case got := <-peekBox:
				if got == nil || got.TraceID != tc.traceID {
					t.Fatalf("Peek: got %v, want TraceID=%d", got, tc.traceID)
				}
				if got.X[0] != tc.x {
					t.Errorf("Peek: X[0] = %.6f, want %.6f", got.X[0], tc.x)
				}
			case <-time.After(testTimeout):
				t.Fatal("DEADLOCK: Peek timed out")
			}

			// Phase 2: Consume
			consumeBox := make(chan *Envelope, 1)
			requests <- TokenRequest{TraceID: tc.traceID, PeekOnly: false, ReplyTo: consumeBox}
			select {
			case got := <-consumeBox:
				if got == nil {
					t.Fatal("Consume returned nil after successful Peek")
				}
			case <-time.After(testTimeout):
				t.Fatal("DEADLOCK: Consume timed out")
			}

			close(requests)
		})
	}
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 2: Weight Read/Update Protocol (WeightReadRequest / WeightUpdateRequest)
//
// These tests simulate the backward pass worker (T7 in this codebase) sending
// new weights to P_W_SplineWeightPlace and verifying correct acknowledgement.
// ───────────────────────────────────────────────────────────────────────────

func TestWeightReadRequest_ReturnsSnapshot(t *testing.T) {
	t.Parallel()

	// Start a real P_W_SplineWeightPlace goroutine (not a mock).
	// This tests the ACTUAL production Place implementation.
	//
	// CPN Property: P_W must return a DEEP COPY (snapshot) of its weights.
	// If it returned a pointer to its internal slice, the caller could mutate
	// P_W's state without going through the proper Update channel — breaking
	// the Actor Model's single-writer guarantee.

	initialSW := NewSplineWeights(5, 3, 0.0, 1.0)
	initialLut := NewLutWeights(5, 0.0, 1.0, 12)
	reads := make(chan WeightReadRequest, 2)
	updates := make(chan WeightUpdateRequest, 2)
	extends := make(chan GridExtendRequest, 1)
	reduces := make(chan GridReduceRequest, 1)

	go P_W_SplineWeightPlace(0, initialSW, initialLut, reads, updates, extends, reduces)

	inbox := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox}

	var snapshot *SplineWeights
	select {
	case snapshot = <-inbox:
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: P_W_SplineWeightPlace did not respond to WeightReadRequest")
	}

	if snapshot == nil {
		t.Fatal("WeightReadRequest returned nil snapshot")
	}
	if len(snapshot.Weights) != len(initialSW.Weights) {
		t.Errorf("Snapshot has %d weights, want %d", len(snapshot.Weights), len(initialSW.Weights))
	}
	if snapshot.Order != initialSW.Order {
		t.Errorf("Snapshot Order = %d, want %d", snapshot.Order, initialSW.Order)
	}

	// Verify snapshot is a COPY: mutating it must not affect subsequent reads.
	snapshot.Weights[0] = 9999.0

	inbox2 := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox2}
	select {
	case snapshot2 := <-inbox2:
		if snapshot2.Weights[0] == 9999.0 {
			t.Error("ACTOR MODEL VIOLATED: Mutating the returned snapshot changed P_W's internal state — P_W must return a deep copy")
		}
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Second WeightReadRequest timed out")
	}

	close(reads)
	close(updates)
	close(extends)
	close(reduces)
}

func TestWeightUpdateRequest_UpdatesAndAcknowledges(t *testing.T) {
	t.Parallel()

	// This test simulates a T7 backprop worker sending new weights to P_W
	// after computing a gradient update, then verifying the update took effect.
	//
	// CPN Property: the update channel is the ONLY path to modify P_W's weights.
	// The acknowledgement (bool on ReplyTo) is P_W's signal to T7 that the
	// weight update has been committed — T7 must not proceed to the next token
	// until it receives this ack, otherwise it may compute the next gradient
	// using stale weights.

	initialSW := NewSplineWeights(5, 3, 0.0, 1.0)
	initialLut := NewLutWeights(5, 0.0, 1.0, 12)
	reads := make(chan WeightReadRequest, 4)
	updates := make(chan WeightUpdateRequest, 2)
	extends := make(chan GridExtendRequest, 1)
	reduces := make(chan GridReduceRequest, 1)

	go P_W_SplineWeightPlace(0, initialSW, initialLut, reads, updates, extends, reduces)

	// Build a new weight vector — all weights set to 0.5 (a known distinctive value).
	newWeights := make([]float64, len(initialSW.Weights))
	for i := range newWeights {
		newWeights[i] = 0.5
	}

	ackChan := make(chan bool, 1)
	updates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: ackChan}

	// Wait for acknowledgement.
	select {
	case ack := <-ackChan:
		if !ack {
			t.Error("WeightUpdateRequest: acknowledgement was false, expected true")
		}
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: P_W_SplineWeightPlace did not acknowledge WeightUpdateRequest")
	}

	// Now read back the weights and verify the update actually took effect.
	inbox := make(chan *SplineWeights, 1)
	reads <- WeightReadRequest{ReplyTo: inbox}

	select {
	case snapshot := <-inbox:
		if snapshot == nil {
			t.Fatal("Post-update read returned nil")
		}
		for i, w := range snapshot.Weights {
			if !floatsAlmostEqual(w, 0.5, 1e-12) {
				t.Errorf("Weight[%d] after update: got %.8f, want 0.5", i, w)
			}
		}
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: Post-update WeightReadRequest timed out")
	}

	close(reads)
	close(updates)
	close(extends)
	close(reduces)
}

func TestWeightUpdateRequest_TableDriven_MultipleUpdates(t *testing.T) {
	t.Parallel()

	// Table-driven test for sequential weight updates.
	// Each update must be committed atomically and independently observable
	// via a subsequent read. This mirrors what happens across training cycles:
	// cycle N's gradient update must be fully visible before cycle N+1 reads.

	tests := []struct {
		name       string
		newWeights []float64 // all elements set to this constant value
		fillValue  float64
	}{
		{"update_to_zero", nil, 0.0},
		{"update_to_one", nil, 1.0},
		{"update_to_half", nil, 0.5},
		{"update_to_negative", nil, -0.3},
	}

	initialSW := NewSplineWeights(5, 3, 0.0, 1.0)
	initialLut := NewLutWeights(5, 0.0, 1.0, 12)
	numWeights := len(initialSW.Weights)

	for _, tc := range tests {
		tc := tc
		// Fill the weight slice with the test's constant value.
		tc.newWeights = make([]float64, numWeights)
		for i := range tc.newWeights {
			tc.newWeights[i] = tc.fillValue
		}
	}

	// A single P_W Place processes all updates in sequence (serial protocol).
	reads := make(chan WeightReadRequest, 2)
	updates := make(chan WeightUpdateRequest, 2)
	extends := make(chan GridExtendRequest, 1)
	reduces := make(chan GridReduceRequest, 1)

	go P_W_SplineWeightPlace(0, initialSW, initialLut, reads, updates, extends, reduces)

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			// Note: NOT parallel — these must be sequential to test ordering.
			ackChan := make(chan bool, 1)
			updates <- WeightUpdateRequest{NewWeights: tc.newWeights, ReplyTo: ackChan}

			select {
			case ack := <-ackChan:
				if !ack {
					t.Errorf("%s: update not acknowledged", tc.name)
					return
				}
			case <-time.After(testTimeout):
				t.Fatalf("DEADLOCK: %s update timed out", tc.name)
			}

			// Read back and verify.
			inbox := make(chan *SplineWeights, 1)
			reads <- WeightReadRequest{ReplyTo: inbox}

			select {
			case snapshot := <-inbox:
				if snapshot == nil {
					t.Fatalf("%s: nil snapshot after update", tc.name)
				}
				for i, w := range snapshot.Weights {
					if !floatsAlmostEqual(w, tc.fillValue, 1e-12) {
						t.Errorf("%s: Weight[%d] = %.8f, want %.8f",
							tc.name, i, w, tc.fillValue)
					}
				}
			case <-time.After(testTimeout):
				t.Fatalf("DEADLOCK: %s post-update read timed out", tc.name)
			}
		})
	}

	close(reads)
	close(updates)
	close(extends)
	close(reduces)
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 3: Concurrency Safety — simultaneous read requests
//
// In a real training cycle, T4_00, T4_01, T4_10, and T4_11 all send
// WeightReadRequests to their respective P_W goroutines concurrently.
// P_W must handle concurrent reads without deadlocking or returning stale data.
// ───────────────────────────────────────────────────────────────────────────

func TestWeightReadRequest_ConcurrentReads_NoDeadlock(t *testing.T) {
	t.Parallel()

	// Launch N concurrent "Transition" goroutines, each sending one read request.
	// All must receive a valid response without deadlocking.
	//
	// CPN property: Places must be non-blocking on reads. If P_W blocks on a
	// read while another channel (updates/extends) is also waiting, it would
	// create a priority inversion — the type of subtle concurrency bug that
	// only appears under load.

	const numConcurrentReaders = 10

	initialSW := NewSplineWeights(5, 3, 0.0, 1.0)
	initialLut := NewLutWeights(5, 0.0, 1.0, 12)
	// Buffer large enough that no reader blocks waiting to enqueue its request.
	reads := make(chan WeightReadRequest, numConcurrentReaders)
	updates := make(chan WeightUpdateRequest, 1)
	extends := make(chan GridExtendRequest, 1)
	reduces := make(chan GridReduceRequest, 1)

	go P_W_SplineWeightPlace(0, initialSW, initialLut, reads, updates, extends, reduces)

	var wg sync.WaitGroup
	errors := make(chan string, numConcurrentReaders)

	for i := 0; i < numConcurrentReaders; i++ {
		wg.Add(1)
		go func(readerID int) {
			defer wg.Done()
			inbox := make(chan *SplineWeights, 1)
			reads <- WeightReadRequest{ReplyTo: inbox}

			select {
			case snapshot := <-inbox:
				if snapshot == nil {
					errors <- "reader received nil snapshot"
				}
				if len(snapshot.Weights) != len(initialSW.Weights) {
					errors <- "reader received snapshot with wrong weight count"
				}
			case <-time.After(testTimeout):
				errors <- "DEADLOCK: concurrent read timed out"
			}
		}(i)
	}

	// Wait for all readers to finish.
	wg.Wait()
	close(errors)

	for errMsg := range errors {
		t.Error(errMsg)
	}

	close(reads)
	close(updates)
	close(extends)
	close(reduces)
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 4: T5_SumTransition integration test
//
// T5 reads from P4 (aggregation place) and writes to P_Loss.
// We mock both sides and verify T5 correctly computes prediction and error.
// ───────────────────────────────────────────────────────────────────────────

func TestT5_SumTransition_ComputesPredictionAndError(t *testing.T) {
	t.Parallel()

	// T5's job:
	//   prediction = sum of Phi values
	//   error      = TrueY - prediction
	//
	// We mock P4 by pre-loading a fake AggregatedToken into the requests channel,
	// and capture the ErrorToken T5 pushes to P_Loss.
	//
	// CPN relevance: if T5 sums incorrectly or computes the wrong error sign,
	// every gradient in the backward pass will point in the wrong direction.

	tests := []struct {
		name               string
		phi                []float64
		trueY              float64
		expectedPrediction float64
		expectedError      float64
	}{
		{
			name:               "simple additive: phi=[0.3, 0.7] Y=1.0",
			phi:                []float64{0.3, 0.7},
			trueY:              1.0,
			expectedPrediction: 1.0,
			expectedError:      0.0, // perfect prediction
		},
		{
			name:               "under-prediction: phi=[0.1, 0.1] Y=0.5",
			phi:                []float64{0.1, 0.1},
			trueY:              0.5,
			expectedPrediction: 0.2,
			expectedError:      0.3, // positive error → weights should increase
		},
		{
			name:               "over-prediction: phi=[0.8, 0.5] Y=0.9",
			phi:                []float64{0.8, 0.5},
			trueY:              0.9,
			expectedPrediction: 1.3,
			expectedError:      -0.4, // negative error → weights should decrease
		},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// p4Requests simulates the channel FROM T5 TO P4.
			// We buffer it so T5 can send its request without blocking on our mock.
			p4Requests := make(chan AggregatedTokenRequest, 1)

			// pLossIngress simulates the channel FROM T5 TO P_Loss.
			pLossIngress := make(chan ErrorToken, 1)

			totalExpected := 1 // process exactly one token
			var wg sync.WaitGroup
			wg.Add(1)

			// Start T5.
			go T5_SumTransition(p4Requests, pLossIngress, totalExpected, &wg)

			// Mock P4: receive T5's request and send back our pre-built AggregatedToken.
			go func() {
				select {
				case req := <-p4Requests:
					token := &AggregatedToken{
						TraceID: req.TraceID,
						Phi:     tc.phi,
						Y:       []float64{tc.trueY},
					}
					req.ReplyTo <- token
				case <-time.After(testTimeout):
					t.Errorf("Mock P4: timed out waiting for T5's request")
				}
			}()

			// Wait for the ErrorToken to arrive on P_Loss's ingress channel.
			var errToken ErrorToken
			select {
			case errToken = <-pLossIngress:
			case <-time.After(testTimeout):
				t.Fatal("DEADLOCK: T5 did not push ErrorToken to pLossIngress")
			}

			// Wait for T5 to finish cleanly.
			done := make(chan struct{})
			go func() { wg.Wait(); close(done) }()
			select {
			case <-done:
			case <-time.After(testTimeout):
				t.Error("T5 goroutine did not exit cleanly")
			}

			// Verify computed values.
			if !floatsAlmostEqual(errToken.Prediction, tc.expectedPrediction, 1e-9) {
				t.Errorf("Prediction: got %.8f, want %.8f", errToken.Prediction, tc.expectedPrediction)
			}
			if !floatsAlmostEqual(errToken.Error, tc.expectedError, 1e-9) {
				t.Errorf("Error: got %.8f, want %.8f", errToken.Error, tc.expectedError)
			}
			if !floatsAlmostEqual(errToken.TrueY, tc.trueY, 1e-12) {
				t.Errorf("TrueY: got %.8f, want %.8f", errToken.TrueY, tc.trueY)
			}
		})
	}
}

func TestT5_SumTransition_ShutdownOnNilToken(t *testing.T) {
	t.Parallel()

	// T5 must shut down cleanly when P4 sends back nil (signalling end of data).
	// If T5 spins forever on a nil response, the WaitGroup.Done() is never called
	// and the training cycle deadlocks at wg.Wait() in main.go.

	p4Requests := make(chan AggregatedTokenRequest, 1)
	pLossIngress := make(chan ErrorToken, 1)

	var wg sync.WaitGroup
	wg.Add(1)
	go T5_SumTransition(p4Requests, pLossIngress, 10, &wg)

	// Mock P4 sends nil → signals "no more data".
	go func() {
		select {
		case req := <-p4Requests:
			req.ReplyTo <- nil // nil = shutdown signal
		case <-time.After(testTimeout):
			t.Errorf("Mock P4: timed out — T5 never sent a request")
		}
	}()

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()

	select {
	case <-done:
		// Clean shutdown — correct behaviour.
	case <-time.After(testTimeout):
		t.Fatal("DEADLOCK: T5 did not exit cleanly after receiving nil token from P4")
	}
}
