# **Implementation Plan: Decoupled Mini-Batching and Adam Optimizer**

**Target Agent:** antigravity

**Objective:** Refactor the KAN-CPN backward pass to decouple Data IO batching from the Weight Update Cadence (mini-batching), and introduce the Adam optimizer to the Spline Weight Places to smooth out learning.

## **Architectural Directives (Agent.md Compliance)**

1. **Strict Bipartite Graph (Place → Transition → Place):** The network must strictly alternate.  
   * BackpropEdgeTransition (Transition) outputs to P\_GradDelta (Place).  
   * T\_BatchUpdateTransition (Transition) consumes exactly batchSize tokens from P\_GradDelta, averages them, and outputs to P\_W\_SplineWeightPlace (Place).  
2. **Strict Actor Model:** Optimizer state (m, v, t) MUST live exclusively inside P\_W\_SplineWeightPlace to prevent race conditions. Do not use sync.Mutex.  
3. **Separation of Concerns:**  
   * BackpropEdgeTransition calculates raw mathematical derivatives across the IO batch.  
   * T\_BatchUpdateTransition fires only when batchSize tokens are available, handling averaging.  
   * P\_W\_SplineWeightPlace handles Adam optimization and state storage.  
4. **Non-Blocking Upstream Gradients:** Transitions must emit ![][image1] immediately for every token so the backward pipeline does not stall waiting for a weight update batch.  
5. **Context-Aware Goroutines:** All long-lived goroutines must accept context.Context as their first parameter to handle timeouts, cancellations, and graceful shutdown.  
6. **Future-Proofing (Hot-Pluggable Functions):** Design the optimizer logic inside P\_W\_SplineWeightPlace to be as generic as possible. The Adam formula only relies on arrays of floats (gradients and weights). Avoid hardcoding spline-specific terminology inside the Adam math loop, paving the way to extract SplineWeights into a generic LearnableEdge interface in the future.

## **Phase 1: Update Payloads (payloads.go / engine\_types.go)**

Add the structures required for the new gradient message passing.

// GradientDeltaRequest represents the raw gradient for an entire IO chunk.  
// Resides in the P\_GradDelta place.  
type GradientDeltaRequest struct {  
	TraceID    uint64  
	RawGrads   \[\]float64 // Sum of the dL/dw array for this IO chunk  
	SampleSize int       // Number of samples (B) in this chunk  
	IsLut      bool  
}

// AveragedGradRequest represents a batched, averaged gradient ready for Adam optimization.  
// Emitted by T\_BatchUpdateTransition to the Weight Place.  
type AveragedGradRequest struct {  
	AvgGrads \[\]float64  
	IsLut    bool  
	ReplyTo  chan bool // Acknowledgement channel  
}

## **Phase 2: Create the Batch Update Transition (T\_BatchUpdateTransition.go)**

Create a new file T\_BatchUpdateTransition.go. In CPN theory, this transition has an input arc weight of batchSize. It collects IO-chunk tokens until the condition is met, divides by the exact totalSamples across all chunks to get the true mathematical average, and resets.

package main

import "context"

// T\_BatchUpdateTransition acts as the discrete batching logic.  
// It fires only when it has collected \`batchSize\` IO chunks from P\_GradDelta.  
func T\_BatchUpdateTransition(  
	ctx context.Context,  
	featureID int,  
	batchSize int,  
	pGradDelta \<-chan GradientDeltaRequest, // Input Place  
	pwUpdates chan\<- AveragedGradRequest,   // Output Place  
) {  
	// The local "arc" collection buffer  
	batch := make(\[\]GradientDeltaRequest, 0, batchSize)

	logf("\[T\_BatchUpdate%d\] Booted. Required arc weight (batch size): %d\\n", featureID, batchSize)

	// Helper function to process and flush the batch  
	flushBatch := func() {  
		if len(batch) \== 0 {  
			return  
		}  
		numBasis := len(batch\[0\].RawGrads)  
		avgGrads := make(\[\]float64, numBasis)  
		totalSamples := 0  
		  
		for \_, bReq := range batch {  
			totalSamples \+= bReq.SampleSize  
			for i, val := range bReq.RawGrads {  
				avgGrads\[i\] \+= val  
			}  
		}  
		  
		// Divide by the true total number of individual samples across all IO chunks  
		for i := range avgGrads {  
			avgGrads\[i\] /= float64(totalSamples)  
		}

		// Push to Output Place (P\_W\_SplineWeightPlace)  
		ack := make(chan bool)  
		select {  
		case \<-ctx.Done():  
			return  
		case pwUpdates \<- AveragedGradRequest{  
			AvgGrads: avgGrads,  
			IsLut:    batch\[0\].IsLut,  
			ReplyTo:  ack,  
		}:  
		}  
		  
		select {  
		case \<-ctx.Done():  
			return  
		case \<-ack: // Wait for weight update to complete  
		}

		// Reset the arc collection buffer for the next firing  
		batch \= batch\[:0\]   
	}

	for {  
		select {  
		case \<-ctx.Done():  
			logf("\[T\_BatchUpdate%d\] Shutting down due to context cancellation.\\n", featureID)  
			return  
		case req, ok := \<-pGradDelta:  
			if \!ok {  
				// Input place closed (End of Dataset signal from BackpropEdgeTransition)  
				flushBatch()  
				logf("\[T\_BatchUpdate%d\] Input channel closed. Shutting down.\\n", featureID)  
				return  
			}  
			  
			batch \= append(batch, req)

			// Transition Firing Condition: Arc weight met  
			if len(batch) \== batchSize {  
				flushBatch()  
			}  
		}  
	}  
}

## **Phase 3: Upgrade P\_W\_SplineWeightPlace.go to Adam**

**Crucial Signature Change:** Modify the function signature of P\_W\_SplineWeightPlace to accept updates \<-chan AveragedGradRequest instead of \<-chan WeightUpdateRequest.

Modify the actor to hold Adam state variables and apply the Adam formula generically.

**Anti-Pattern Warning:** Do not interpolate m and v during grid extensions\! Because the knot vector changes, the basis functions completely change shape, invalidating old moment history. The optimizer must be reset.

// Inside P\_W\_SplineWeightPlace(...) before the select loop:

	// Adam Optimizer State (Generic for any float64 weight array)  
	numBasis := len(current.Weights)  
	m := make(\[\]float64, numBasis) // 1st moment  
	v := make(\[\]float64, numBasis) // 2nd moment  
	t := 0.0                       // Time step  
	beta1, beta2, epsilon := 0.9, 0.999, 1e-8

	// ... \[Inside the select block, replace EVENT B:\] ...

		// EVENT B: T\_BatchUpdateTransition has fired and sent an averaged gradient.  
		// Apply the appropriate Optimizer rule.  
		case req, ok := \<-updates: // Note: updates is now \<-chan AveragedGradRequest  
			if \!ok {  
				updates \= nil  
				continue  
			}  
			  
			if req.IsLut {  
				// LUTs use int32 arrays for high performance inference. Applying full Adam   
				// (with float64 divisions and square roots) defeats the performance purpose   
				// and introduces quantization errors. We use a simple Averaged SGD update.  
				for i, g := range req.AvgGrads {  
					// Scale the averaged gradient by the learning rate and round to nearest int  
					delta := int32(math.Round(learningRate \* g))  
					// KANs use error \= True \- Pred, so gradient rule requires addition  
					currentLut.LUT\[i\] \+= delta  
				}  
			} else {  
				t++ // Increment time step for Adam  
				for i, g := range req.AvgGrads {  
					// KANs use error \= True \- Pred, so gradient rule requires addition  
					  
					m\[i\] \= beta1\*m\[i\] \+ (1-beta1)\*g  
					v\[i\] \= beta2\*v\[i\] \+ (1-beta2)\*(g\*g)

					mHat := m\[i\] / (1 \- math.Pow(beta1, t))  
					vHat := v\[i\] / (1 \- math.Pow(beta2, t))

					// Apply bias-corrected Adam update.   
                    // This logic is agnostic to what the weights mathematically represent.  
					current.Weights\[i\] \+= learningRate \* (mHat / (math.Sqrt(vHat) \+ epsilon))  
				}  
			}  
			  
			logf("\[P\_W%d: Weight Place\] Weights updated (LUT=%v, t=%v).\\n", featureID, req.IsLut, t)  
			req.ReplyTo \<- true

		// ... \[Inside the select block, modify EVENT C (Extends) and D (Reduces)\] ...  
		  
		// When the grid is extended or reduced, the underlying basis functions change.  
		// You MUST reset the Adam optimizer state. Do not interpolate m and v.  
		case req, ok := \<-extends:  
			// ... existing extension logic for current.Weights ...  
			  
			// NEW: Reset Adam State for the new grid (Warm Restart)  
			newNumBasis := len(current.Weights)  
			m \= make(\[\]float64, newNumBasis)  
			v \= make(\[\]float64, newNumBasis)  
			t \= 0.0  
			  
			// ... reply ...

		case req, ok := \<-reduces:  
			// ... existing reduction logic for current.Weights ...  
			  
			// NEW: Reset Adam State for the new grid (Warm Restart)  
			newNumBasis := len(current.Weights)  
			m \= make(\[\]float64, newNumBasis)  
			v \= make(\[\]float64, newNumBasis)  
			t \= 0.0  
			  
			// ... reply ...

## **Phase 4: Refactor BackpropEdgeTransition.go**

Remove the immediate weight update inside the IO batch loop. Sum the raw gradients across the entire IO batch, and send ONE GradientDeltaRequest to the P\_GradDelta place.

**Crucial Changes:**

1. **Remove Learning Rate Multiplication:** Ensure b.learningRate \* is completely stripped from the gradient accumulation here. The learning rate is now applied exclusively by P\_W\_SplineWeightPlace.  
2. **Preserve Inner Loop (Option A):** Accumulate the sum over the B samples per token.  
3. **Channel Closure:** BackpropEdgeTransition must defer close(pGradDelta).

// Add to the top of BackpropEdgeTransition Run():  
func (b \*BackpropEdgeTransition) Run(...) {  
	defer wg.Done()  
	// NEW: Close the output place channel when done to signal end-of-dataset  
	defer close(pGradDelta) 

    // ... loop ...

// Step 4 & 5 Replacement inside BackpropEdgeTransition Run():  
		B := len(token.Payload.ErrorVals)  
		rawGradsAccum := make(\[\]float64, numBasis)  
		upstreamGrads := make(\[\]float64, B)

		// Loop over all samples in the IO batch  
		for sample := 0; sample \< B; sample++ {  
			errVal := token.Payload.ErrorVals\[sample\]  
			x := basisToken.X\[sample\]\[b.inputIndex\]  
			weightedBasisSum := 0.0

			for i := 0; i \< numBasis; i++ {  
				bv := spline\_math.B\_i\_k(i, b.order, x, sw.Grid)  
				weightedBasisSum \+= sw.Weights\[i\] \* bv  
				  
				// Accumulate raw gradient (dL/dw) across the IO batch.  
				// Error is (True \- Pred), factor of 2 comes from MSE derivative.  
				// CRITICAL: DO NOT multiply by b.learningRate here\!  
				rawGradsAccum\[i\] \+= 2 \* errVal \* bv  
			}  
			upstreamGrads\[sample\] \= errVal \* weightedBasisSum  
		}

		// Step 5: Send ONE aggregated raw delta for the entire IO batch  
		pGradDelta \<- GradientDeltaRequest{   
			TraceID:    expectedID,  
			RawGrads:   rawGradsAccum,  
			SampleSize: B,  
			IsLut:      false, // Note: LutBackpropEdgeTransition will set this to true  
		}

		// Step 6: IMMEDIATELY emit batched dL/dh. Do not wait for the batching transition.  
		if b.gradIngress \!= nil {  
			b.gradIngress \<- Token\[GradientPayload\]{  
				TraceIDs: token.TraceIDs,  
				BatchID:  token.BatchID,  
				Payload: GradientPayload{  
					HiddenIndex: b.srcNodeIndex,  
					ErrorVals:   upstreamGrads,  
				},  
			}  
		}

## **Phase 5: Pipeline Assembly (main.go)**

Update main.go to wire the new components honoring Place → Transition → Place. **Crucially, replace WeightUpdateRequest channel instantiation with AveragedGradRequest.**

1. Create a GradientDeltaRequest channel for each edge. This acts as the P\_GradDelta place.  
2. Ensure that the channels created for weight updates (previously make(chan WeightUpdateRequest)) are instantiated as make(chan AveragedGradRequest).  
3. Boot T\_BatchUpdateTransition for each edge. Feed it the P\_GradDelta channel as input, and the AveragedGradRequest channel of that edge's P\_W\_SplineWeightPlace as output. Note that it no longer requires totalExpected.  
4. Ensure the application's root context.Context is passed to the new transition.  
5. Pass the P\_GradDelta channel to the corresponding BackpropEdgeTransition (and LutBackpropEdgeTransition).

## **Quality Assurance Checklist**

* \[ \] Ensure P\_W\_SplineWeightPlace.go function signature has been updated to accept \<-chan AveragedGradRequest.  
* \[ \] Ensure main.go instantiates make(chan AveragedGradRequest) instead of WeightUpdateRequest for the weight places.  
* \[ \] Ensure LutBackpropEdgeTransition.go is similarly refactored to send a single GradientDeltaRequest with SampleSize: B and IsLut: true, that the b.learningRate multiplication is completely removed, and that it defers close(pGradDelta).  
* \[ \] Verify that extends and reduces signals in P\_W\_SplineWeightPlace reset m, v (via reallocation) and t to zero.  
* \[ \] Confirm BatchSize from network\_config.yaml is passed all the way down to T\_BatchUpdateTransition.  
* \[ \] Confirm whether the EdgeBehaviour interface, SplineEdgeBehaviour.Update(), and LutEdgeBehaviour.Update() (used in lut\_v2 and spline\_v2 modes) are live production paths. If so, refactor their Update() methods and interfaces to emit/accept GradientDeltaRequest. If not, note them as deferred/dead code to avoid unnecessary refactoring per AGENTS.md §3.2.

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADoAAAAaCAYAAADmF08eAAADbUlEQVR4Xu1XPWgUURDe4AkRBH+DeH8vd6goCCpXRWyUWFgokkIFxcbCJmAldoJIEJWABLUIAYkQgxjsIoIWgTSirUJKkRBBCKJgEaLR79t9E2cn7+5ywR/Q/WDY25l5M9/Om3kviaIMGTK0gJxzbqBare6whj+Ozs7OUyDzolwuv4M8LRaLG8UG/VZIP2TQyEWsa9dxQiiVSrvhN9zMV3GI80PW4Pdl6KbIC/brdk3LQJD1PtE8ZASqNrHVarXVlUplC+zHYfuKpCcKhUKRa1SIuiBZxrZ6C8VB8q/yRb4J+Q45bdesCCDUjWALSHbe2ggmYsJIFWE5wJrHkIrVh0AONj/WDkBmIbu0fkXo6OhYi0ATkFdItsHaqaMN8tnamiCHtQesMgThoPOjk/YwJz9W+7YEtN8mVO8Kgkz5lplFkntRYMegr8H+hR9rbY3AncQhtM7qCZ0fMikcIpXf+S5C/rPKl9LLkVLhwoDjIcg0AlyIklmYYUAGtr4E28nbW6osCVkdYfMj/k7hoNzaWHif9zV89lKH3wchc03nHk77IB8ZRKqCRcOu/hzwehhjQpygx6yxHnhquuRgSSGUnxAO8p7P5zfj/Q1kBrG2iV66C89LoguBpEch83p2XDJ/wflUCYOFwBw5ENlu9fDtggwZdTC/OgMWR0ONS5/oCLz3uGSXe7Q+BRL1hFMf5XXBtiQhEoNM8MAwZhK/w7vS6LlDt2wHNMgv+kUOflwW4NctuuhnO7/Hs6r0acB41CXVSN2V1FlSAraIX5OqrLfVQOgh21Tree/Cf4xPrW+QPz50FAcZl2ne2cqvQh1klD6iXwJWxyVV0v3NAY/bkonwvCoGfEQ73scNiRg8TaF/FjoUqNNxBPXy+12KOXCdGpdxchBH5wvC+P46Ct/PNLikIrI7bVh0Eu+TnvgNSJf4c/bw/sGlW4Wn9H6se+lj2WTcjSEdR9Ag/zfFoavsx8UUhAXkgRXvMmyHuV7bU4DjEchbyH3Icyy4hucnyBNIf5QQPeeSFmsmtyOTjPMK/YhtZ4EL5IeccZ4DXHJ+PuecKZbvOPqxrR9oWxDy96scLnzyAo8aVWiZAIFeErV6DZufUBxiu//HYgmfX8l1xfCt98gtbed/C3627kZ/s9q/G2wnfORgvb9tM2TIkOG/ww+R3S5aVFbNEAAAAABJRU5ErkJggg==>