package main

import "math"

// PWSplineWeightPlace is the Actor that owns the learnable weights for one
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
func PWSplineWeightPlace(
	featureID int,
	initial SplineWeights,
	initialLut *LutWeights,
	reads <-chan WeightReadRequest,
	updates <-chan AveragedGradRequest,
	learningRate float64,
	extends <-chan GridExtendRequest,
	reduces <-chan GridReduceRequest,
) {
	// The current weights. Only this goroutine touches this variable.
	current := SplineWeights{
		Grid:    append([]float64{}, initial.Grid...),
		Weights: append([]float64{}, initial.Weights...),
		Order:   initial.Order,
		MinX:    initial.MinX,
		MaxX:    initial.MaxX,
	}

	// The current LUT weights for the parallel execution path.
	currentLut := initialLut

	logf("[P_W%d: Weight Place] Booted. %d basis weights loaded (order %d).\n",
		featureID, len(current.Weights), current.Order)

	// Adam Optimizer State
	numBasis := len(current.Weights)
	m := make([]float64, numBasis) // 1st moment
	v := make([]float64, numBasis) // 2nd moment
	t := 0.0                       // Time step
	beta1, beta2, epsilon := 0.9, 0.999, 1e-8

	for {
		// Exit cleanly when all three input channels are closed.
		if reads == nil && updates == nil && extends == nil && reduces == nil {
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this shutdown log in non-verbose modes.
			logf("[P_W%d: Weight Place] All channels closed. Shutting down.\n", featureID)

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
			if req.ReplyToLut != nil {
				// Educational Comment for Beginner Go Programmers:
				// Deep copying is critical in concurrent Go programs. Here we copy the LUT slice
				// to a new slice to prevent other goroutines from modifying the internal Place state.
				snapshotLut := LutWeights{
					NumBins:    currentLut.NumBins,
					MinX:       currentLut.MinX,
					MaxX:       currentLut.MaxX,
					ScaleShift: currentLut.ScaleShift,
					LUT:        append([]int32{}, currentLut.LUT...),
				}
				req.ReplyToLut <- &snapshotLut
			} else {
				snapshot := SplineWeights{
					Grid:    append([]float64{}, current.Grid...),
					Weights: append([]float64{}, current.Weights...),
					Order:   current.Order,
					MinX:    current.MinX,
					MaxX:    current.MaxX,
				}
				req.ReplyTo <- &snapshot
			}

		// EVENT B: T_BatchUpdateTransition has fired and sent an averaged gradient.
		// Apply the appropriate optimiser rule.
		case req, ok := <-updates:
			if !ok {
				updates = nil
				continue
			}
			if req.IsLut {
				for i, g := range req.AvgGrads {
					delta := int32(math.Round(learningRate * g))
					currentLut.LUT[i] += delta
				}
			} else {
				t++
				for i, g := range req.AvgGrads {
					m[i] = beta1*m[i] + (1-beta1)*g
					v[i] = beta2*v[i] + (1-beta2)*(g*g)

					mHat := m[i] / (1 - math.Pow(beta1, t))
					vHat := v[i] / (1 - math.Pow(beta2, t))

					current.Weights[i] += learningRate * (mHat / (math.Sqrt(vHat) + epsilon))
				}
			}
			logf("[P_W%d: Weight Place] Weights updated (LUT=%v, t=%v).\n", featureID, req.IsLut, t)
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

			newSW := NewSplineWeights(req.NewGridSize, current.Order, current.MinX, current.MaxX)
			oldNumBasis := len(current.Weights)
			newNumBasis := len(newSW.Weights)

			grevillePoints := make([]float64, newNumBasis)
			for i := 0; i < newNumBasis; i++ {
				sum := 0.0
				for k := 1; k <= current.Order; k++ {
					sum += newSW.Grid[i+k]
				}
				grevillePoints[i] = sum / float64(current.Order)
			}

			lo := current.Grid[current.Order]
			hi := current.Grid[len(current.Grid)-current.Order-1]
			for i, xi := range grevillePoints {
				if xi < lo {
					xi = lo
				}
				if xi > hi {
					xi = hi
				}
				newSW.Weights[i] = EvaluateSpline(xi, current.Weights, current.Grid, current.Order)
			}

			current = newSW

			// Reset Adam state for the new grid (warm restart).
			newNumBasis = len(current.Weights)
			m = make([]float64, newNumBasis)
			v = make([]float64, newNumBasis)
			t = 0.0

			currentLut = NewLutWeights(newNumBasis, current.MinX, current.MaxX, currentLut.ScaleShift)

			logf("[P_W%d] Grid extended: %d → %d basis weights\n",
				featureID, oldNumBasis, newNumBasis)

			// Send the new weights back so main.go can track the update.
			snapshot := SplineWeights{
				Grid:    append([]float64{}, current.Grid...),
				Weights: append([]float64{}, current.Weights...),
				Order:   current.Order,
				MinX:    current.MinX,
				MaxX:    current.MaxX,
			}
			req.ReplyTo <- snapshot

		// EVENT D: Grid reduction has been triggered.
		// We project onto a coarser grid using Greville collocation points.
		case req, ok := <-reduces:
			if !ok {
				reduces = nil
				continue
			}

			if req.NewGridSize < current.Order {
				req.ReplyTo <- SplineWeights{
					Grid:    append([]float64{}, current.Grid...),
					Weights: append([]float64{}, current.Weights...),
					Order:   current.Order,
					MinX:    current.MinX,
					MaxX:    current.MaxX,
				}
				continue
			}

			newSW := NewSplineWeights(req.NewGridSize, current.Order, current.MinX, current.MaxX)
			newNumBasis := len(newSW.Weights)
			lo := current.Grid[current.Order]
			hi := current.Grid[len(current.Grid)-current.Order-1]

			for i := 0; i < newNumBasis; i++ {
				sum := 0.0
				for k := 1; k <= current.Order; k++ {
					sum += newSW.Grid[i+k]
				}
				xi := sum / float64(current.Order)
				if xi < lo {
					xi = lo
				}
				if xi > hi {
					xi = hi
				}
				newSW.Weights[i] = EvaluateSpline(xi, current.Weights, current.Grid, current.Order)
			}

			oldSize := len(current.Weights)
			current = newSW

			// Reset Adam state for the new grid (warm restart).
			newNumBasis = len(current.Weights)
			m = make([]float64, newNumBasis)
			v = make([]float64, newNumBasis)
			t = 0.0

			currentLut = NewLutWeights(newNumBasis, current.MinX, current.MaxX, currentLut.ScaleShift)

			logf("[P_W%d] Grid reduced: %d → %d basis weights\n",
				featureID, oldSize, len(current.Weights))

			req.ReplyTo <- SplineWeights{
				Grid:    append([]float64{}, current.Grid...),
				Weights: append([]float64{}, current.Weights...),
				Order:   current.Order,
				MinX:    current.MinX,
				MaxX:    current.MaxX,
			}
		}
	}
}
