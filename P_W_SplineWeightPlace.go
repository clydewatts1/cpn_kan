package main

import "fmt"

// P_W_SplineWeightPlace is the Actor that owns the learnable weights for one
// KAN edge (one input feature's spline). It is the ONLY goroutine that can
// read or write the weight slice — this is how the Actor Model prevents races.
//
// It listens on three channels:
//
//	reads   — T4 reads weights before every forward pass evaluation
//	          T6 reads weights before computing the gradient
//	updates — T6 writes a new weight vector after computing the gradient
//	extends — main.go sends a GridExtendRequest when converging to a new grid size
//
// The Place never blocks its callers: reads are always served immediately
// (returning a snapshot), updates replace the internal slice atomically, and
// extensions fit new weights to the old curve via point interpolation.
func P_W_SplineWeightPlace(
	featureID int,
	initial SplineWeights,
	reads <-chan WeightReadRequest,
	updates <-chan WeightUpdateRequest,
	extends <-chan GridExtendRequest,
) {
	// The current weights. Only this goroutine touches this variable.
	current := SplineWeights{
		Grid:    append([]float64{}, initial.Grid...),
		Weights: append([]float64{}, initial.Weights...),
		Order:   initial.Order,
	}

	fmt.Printf("[P_W%d: Weight Place] Booted. %d basis weights loaded (order %d).\n",
		featureID, len(current.Weights), current.Order)

	for {
		// Exit cleanly when all three input channels are closed.
		if reads == nil && updates == nil && extends == nil {
			fmt.Printf("[P_W%d: Weight Place] All channels closed. Shutting down.\n", featureID)
			return
		}

		select {

		// EVENT A: A transition (T4 or T6) wants to read the current weights.
		// We send a deep copy — the caller can use it without holding a lock,
		// and we remain free to accept an update on the next select iteration.
		case req, ok := <-reads:
			if !ok {
				reads = nil
				continue
			}
			snapshot := SplineWeights{
				Grid:    append([]float64{}, current.Grid...),
				Weights: append([]float64{}, current.Weights...),
				Order:   current.Order,
			}
			req.ReplyTo <- &snapshot

		// EVENT B: T6 has computed a gradient and wants to write new weights.
		// We replace the internal slice and acknowledge so T6 can move on.
		case req, ok := <-updates:
			if !ok {
				updates = nil
				continue
			}
			current.Weights = append([]float64{}, req.NewWeights...)
			fmt.Printf("[P_W%d: Weight Place] Weights updated.\n", featureID)
			req.ReplyTo <- true

		// EVENT C: Grid extension has been triggered.
		// We fit the new weights to the old spline curve via point interpolation:
		// sample the old spline at newNumBasis points and use those as the new weights.
		// This preserves the learned curve while giving the finer grid room to add detail.
		case req, ok := <-extends:
			if !ok {
				extends = nil
				continue
			}

			// Build the new extended knot grid.
			newWeights := NewSplineWeights(req.NewGridSize, current.Order)
			oldNumBasis := len(current.Weights)
			newNumBasis := len(newWeights.Weights)

			fmt.Printf("[P_W%d: EXTEND DEBUG] NewGridSize=%d, oldNumBasis=%d, newNumBasis=%d, newWeights.Grid len=%d, newWeights.Weights len=%d\n",
				featureID, req.NewGridSize, oldNumBasis, newNumBasis, len(newWeights.Grid), len(newWeights.Weights))

			// Point interpolation: sample the old spline at newNumBasis evenly spaced points.
			// For each new basis function i, evaluate the old spline at x_i = i / (newNumBasis - 1)
			// and set the new weight to that value.
			//
			// This is a simplified least-squares fit that works well when the new grid is
			// a refinement (double resolution) of the old grid.
			for i := 0; i < newNumBasis; i++ {
				// Compute sample point x_i in [0,1].
				var xi float64
				if newNumBasis > 1 {
					xi = float64(i) / float64(newNumBasis-1)
				} else {
					xi = 0.5
				}

				// Evaluate the old spline at xi using Cox-de Boor recursion.
				oldValue := EvaluateSpline(xi, current.Weights, current.Grid, current.Order)

				// Set the new weight to the old spline value at this point.
				newWeights.Weights[i] = oldValue
			}

			fmt.Printf("[P_W%d: INTERPOLATE DEBUG] After interpolation, newWeights.Weights len=%d, first few values: %v\n",
				featureID, len(newWeights.Weights), newWeights.Weights[:min(3, len(newWeights.Weights))])

			// Replace current with the new finer-grid weights.
			oldGridSize := current.Grid[len(current.Grid)-1] * float64(len(current.Grid)-1)
			newGridSize := newWeights.Grid[len(newWeights.Grid)-1] * float64(len(newWeights.Grid)-1)
			current = newWeights

			fmt.Printf("[P_W%d: CURRENT UPDATE DEBUG] Current now has Grid len=%d, Weights len=%d\n",
				featureID, len(current.Grid), len(current.Weights))

			fmt.Printf("[P_W%d] Grid extended: %.0f → %.0f intervals, %d → %d basis weights\n",
				featureID, oldGridSize, newGridSize, oldNumBasis, newNumBasis)

			// Send the new weights back so main.go can track the update.
			snapshot := SplineWeights{
				Grid:    append([]float64{}, current.Grid...),
				Weights: append([]float64{}, current.Weights...),
				Order:   current.Order,
			}
			req.ReplyTo <- snapshot
		}
	}
}
