package main

// EdgeBehaviour defines the computation-specific contract for a KAN edge.
//
// An EdgeBehaviour implementation holds no routing state — it knows nothing
// about channels, places, or the CPN topology. It knows only how to:
//   - evaluate a forward activation given an input and weight snapshot
//   - compute a weight update given a gradient signal and basis input
//   - read and write its weights via the P_W request protocol
//
// This separation allows new edge types (Linear, Sinusoidal, Symbolic, etc.)
// to be added as single-file implementations without touching the routing
// infrastructure in EdgeTransitionWorker.
//
// See SESSION_G.md for the design rationale.
type EdgeBehaviour interface {
	ForwardLabel() string

	// Evaluate computes φ(x) from input x.
	// The implementation sends on pwReads and manages its own reply channel.
	Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error)

	// Update computes the weight delta from errVal and basis point x.
	// Returns the weighted basis sum for upstream gradient propagation.
	// The implementation manages its own weight inbox and ack channels.
	Update(
		x float64,
		errVal float64,
		pwReads chan<- WeightReadRequest,
		pwUpdates chan<- WeightUpdateRequest,
	) (weightedBasisSum float64, err error)
}
