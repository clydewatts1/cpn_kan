# **Implementation Plan: Decoupled Mini-Batching and Adam Optimizer**

**Target Agent:** antigravity

**Objective:** Refactor the KAN-CPN backward pass to decouple Data IO batching from the Weight Update Cadence (mini-batching), and introduce the Adam optimizer to the Spline Weight Places to smooth out learning.

## **Architectural Directives (Agent.md Compliance)**

1. **Strict Actor Model:** Optimizer state (m, v, t) MUST live exclusively inside P\_W\_SplineWeightPlace to prevent race conditions. Do not use sync.Mutex.  
2. **Separation of Concerns:** \* BackpropEdgeTransition calculates single-token mathematical derivatives.  
   * P\_GradAccum\_Place (New) handles batch counting, accumulation, and averaging.  
   * P\_W\_SplineWeightPlace handles Adam optimization and state storage.  
3. **Non-Blocking Upstream Gradients:** Transitions must emit dL/dh immediately for every token so the backward pipeline does not stall waiting for a weight update batch.
4. Follow AGENTS.md strictly


## **Phase 1: Update Payloads (payloads.go / engine\_types.go)**

Add the structures required for the new gradient message passing.

// GradientDeltaRequest represents the raw gradient for a single token pass.  
// Sent by Backprop transitions to the Aggregator Place.  
type GradientDeltaRequest struct {  
	TraceID  uint64  
	RawGrads \[\]float64 // The dL/dw array for this specific feature  
	IsLut    bool  
}

// AveragedGradRequest represents a batched, averaged gradient ready for Adam optimization.  
// Sent by the Aggregator Place to the Weight Place.  
type AveragedGradRequest struct {  
	AvgGrads \[\]float64  
	IsLut    bool  
	ReplyTo  chan bool // Acknowledgement channel  
}

## **Phase 2: Create the Aggregator Place (P\_GradAccum\_Place.go)**

Create a new file P\_GradAccum\_Place.go. This place sits between the transitions and the weight place. It accumulates gradients and flushes them when batchSize is reached OR when the dataset finishes (totalExpected).

package main

// P\_GradAccum\_Place acts as a synchronization barrier for mini-batching.  
// It receives raw gradient deltas from backprop workers, averages them,  
// and sends them to the Weight Place at a specified cadence.  
func P\_GradAccum\_Place(  
	featureID int,  
	batchSize int,  
	totalExpected int,  
	ingress \<-chan GradientDeltaRequest,  
	pwUpdates chan\<- AveragedGradRequest,  
) {  
	var accumulators \[\]float64  
	batchCount := 0  
	totalProcessed := 0

	logf("\[P\_Accum%d\] Booted. Cadence: %d\\n", featureID, batchSize)

	for req := range ingress {  
		totalProcessed++

		// 1\. Initialize accumulators on first receipt  
		if accumulators \== nil {  
			accumulators \= make(\[\]float64, len(req.RawGrads))  
		}

		// 2\. Accumulate raw gradients  
		for i, val := range req.RawGrads {  
			accumulators\[i\] \+= val  
		}  
		batchCount++

		// 3\. Check if we need to flush (Batch Full OR End of Dataset)  
		if batchCount \== batchSize || totalProcessed \== totalExpected {  
			avgGrads := make(\[\]float64, len(accumulators))  
			for i := range avgGrads {  
				avgGrads\[i\] \= accumulators\[i\] / float64(batchCount)  
			}

			// Block until the Weight Place accepts the batched update  
			ack := make(chan bool)  
			pwUpdates \<- AveragedGradRequest{  
				AvgGrads: avgGrads,  
				IsLut:    req.IsLut,  
				ReplyTo:  ack,  
			}  
			\<-ack // Wait for Adam to finish

			// Reset for the next batch  
			for i := range accumulators {  
				accumulators\[i\] \= 0.0  
			}  
			batchCount \= 0  
		}  
	}  
}

## **Phase 3: Upgrade P\_W\_SplineWeightPlace.go to Adam**

Modify the actor to hold Adam state variables and apply the Adam formula.

**Anti-Pattern Warning:** Do not reallocate m and v arrays on every loop. Allocate them once before the for { select } loop.

// Inside P\_W\_SplineWeightPlace(...) before the select loop:

	// Adam Optimizer State  
	numBasis := len(current.Weights)  
	m := make(\[\]float64, numBasis) // 1st moment  
	v := make(\[\]float64, numBasis) // 2nd moment  
	t := 0.0                       // Time step  
	beta1, beta2, epsilon := 0.9, 0.999, 1e-8

	// ... \[Inside the select block, replace EVENT B:\] ...

		// EVENT B: The Aggregator Place has sent a batched gradient.  
		// Apply the Adam Optimizer rule.  
		case req, ok := \<-updates: // Note: updates is now \<-chan AveragedGradRequest  
			if \!ok {  
				updates \= nil  
				continue  
			}  
			  
			t++ // Increment time step for Adam  
			  
			if req.IsLut {  
				// Implement LUT Adam/SGD equivalent here if required, or simple averaged update  
                // (Omitted for brevity, follow similar pattern)  
			} else {  
				for i, g := range req.AvgGrads {  
                    // KANs use error \= True \- Pred, so gradient rule requires addition  
					// to move weights in the correct direction.  
					  
					m\[i\] \= beta1\*m\[i\] \+ (1-beta1)\*g  
					v\[i\] \= beta2\*v\[i\] \+ (1-beta2)\*(g\*g)

					mHat := m\[i\] / (1 \- math.Pow(beta1, t))  
					vHat := v\[i\] / (1 \- math.Pow(beta2, t))

					// Apply bias-corrected Adam update  
					current.Weights\[i\] \+= learningRate \* (mHat / (math.Sqrt(vHat) \+ epsilon))  
				}  
			}  
			  
			logf("\[P\_W%d: Weight Place\] Adam Weights updated (t=%v).\\n", featureID, t)  
			req.ReplyTo \<- true

        // EVENT C (extends) and D (reduces) MUST also resize the \`m\` and \`v\` arrays\!  
        // When grid size changes, you must re-interpolate m and v just like current.Weights.

## **Phase 4: Refactor BackpropEdgeTransition.go**

Remove the immediate weight update and replace it with sending a delta to the aggregator.

// Step 4 & 5 Replacement inside BackpropEdgeTransition Run():

		rawGrads := make(\[\]float64, numBasis)  
		weightedBasisSum := 0.0

		for i := 0; i \< numBasis; i++ {  
			bv := basisFunction(i, b.order, x, sw.Grid)  
			weightedBasisSum \+= sw.Weights\[i\] \* bv  
			  
			// Raw gradient calculation (dL/dw)  
            // Error is (True \- Pred), factor of 2 comes from MSE derivative  
			rawGrads\[i\] \= 2 \* errVal \* bv   
		}

		// Step 5: Send raw delta to the Accumulator Place (Do NOT apply learning rate here)  
		accumRequests \<- GradientDeltaRequest{ // accumRequests replaces pwUpdates in the struct  
			TraceID:  expectedID,  
			RawGrads: rawGrads,  
			IsLut:    false,  
		}

		// Step 6: IMMEDIATELY emit dL/dh. Do not wait for the accumulator.  
		if gradIngress \!= nil {  
			gradIngress \<- GradientToken{  
				// ... (existing code) ...  
			}  
		}

## **Phase 5: Pipeline Assembly (main.go)**

Update main.go to wire the new places:

1. Create a GradientDeltaRequest channel for each edge.  
2. Boot P\_GradAccum\_Place for each edge, feeding into the AveragedGradRequest channel of that edge's P\_W\_SplineWeightPlace.  
3. Pass the GradientDeltaRequest channel to the corresponding BackpropEdgeTransition.

## **Quality Assurance Checklist**

* \[ \] Ensure LutBackpropEdgeTransition.go is similarly refactored to send deltas.  
* \[ \] Verify that extends and reduces signals in P\_W\_SplineWeightPlace correctly resize the Adam m and v slices (zero padding or interpolation). This is critical; otherwise, an index out-of-bounds panic will occur after grid extension.  
* \[ \] Confirm BatchSize from network\_config.yaml is passed all the way down to P\_GradAccum\_Place.