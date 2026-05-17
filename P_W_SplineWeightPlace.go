package main

import "fmt"

// P_W_SplineWeightPlace is the Actor that owns the learnable weights for one
// KAN edge (one input feature's spline). It is the ONLY goroutine that can
// read or write the weight slice — this is how the Actor Model prevents races.
//
// It listens on two channels:
//   reads   — T4 reads weights before every forward pass evaluation
//             T6 reads weights before computing the gradient
//   updates — T6 writes a new weight vector after computing the gradient
//
// The Place never blocks its callers: reads are always served immediately
// (returning a snapshot), and updates replace the internal slice atomically.
func P_W_SplineWeightPlace(
	featureID int,
	initial   SplineWeights,
	reads     <-chan WeightReadRequest,
	updates   <-chan WeightUpdateRequest,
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
		// Exit cleanly when both input channels are closed.
		if reads == nil && updates == nil {
			fmt.Printf("[P_W%d: Weight Place] Both channels closed. Shutting down.\n", featureID)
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
		}
	}
}
