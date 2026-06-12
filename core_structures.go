// Package main is the entry point for our application.
// In a larger project, you might put these in a separate folder (package) like 'types' or 'engine'.
//
// This file now contains only Envelope, WeightReadRequest, WeightUpdateRequest,
// AggregatedToken, and AggregatedTokenRequest. The legacy peek/consume protocol types
// have been removed.
package main

// RawData represents the raw information as it first enters your system,
// before it gets picked up by the orchestration engine.
type RawData struct {
	// X represents our input features.
	// By using a Go slice ([]float64), it can hold a single number [1.5],
	// a 2D coordinate [1.5, 2.0], or an N-dimensional mathematical vector.
	X []float64

	// Y represents our target or expected output.
	// We also use a slice here in case your target is multi-dimensional.
	Y []float64
}

// Envelope is the "Colored Token" that moves through your Petri Net.
// It wraps the raw mathematical data with routing metadata.
type Envelope struct {
	// TraceID is the unique identifier for this specific piece of data.
	// This is critical. When data splits (like X[1] and X[2] in your diagram),
	// the TraceID allows downstream Transitions to match them back together.
	TraceID uint64

	// FeatureIndices (The precise "Color" of the token)
	// This slice holds the exact original indices of the data currently inside X.
	// - If it holds the whole original array [X0, X1, X2], this might be [0, 1, 2]
	// - If it holds a subset like [X0, X1], this will be [0, 1]
	// - If it holds non-adjacent features like [X0, X5], this will be [0, 5]
	FeatureIndices []int

	// The actual mathematical payload
	X []float64
	Y []float64
}

// ---------------------------------------------------------
// 2. THE ACTOR MESSAGES (How Transitions talk to Places)
// ---------------------------------------------------------

// RawTokenRequest is the simpler "letter" used with S1_RawDataPlace.
// It is sent by downstream transitions (like T2) to ask S1 for the next raw vector.
// Unlike TokenRequest, it does not need a TraceID because S1 is a FIFO queue —
// you just ask for "the next one" without specifying which one you want.
type RawTokenRequest struct {
	// ReplyTo is the private channel S1 will use to send the RawData back.
	// A pointer (*RawData) is used so S1 can send nil when the vault is empty.
	ReplyTo chan *RawData
}

// TokenRequest is the formal "letter" a Transition sends to a Smart Place
// when it wants to query or extract an Envelope.
type TokenRequest struct {
	// TraceID tells the Place exactly which token the Transition is looking for.
	TraceID uint64

	// PeekOnly controls the "Two-Phase Commit".
	// If true: "Just tell me if you have it, but don't delete it." (Phase 1)
	// If false: "I am ready. Give it to me and delete it from your vault." (Phase 2)
	PeekOnly bool

	// ReplyTo is a private channel created by the Transition.
	// The Transition slips this empty channel into the request so the Place
	// has a secure, direct wire to send the answer back.
	//
	// We use a pointer (*Envelope) instead of a regular Envelope.
	// Why? Because if the Place doesn't have the token, it can send back 'nil' (nothing).
	ReplyTo chan *Envelope
}

// ---------------------------------------------------------
// PHASE 2 TYPES — Backward pass: weights, loss, gradients
// ---------------------------------------------------------

// SplineWeights is the data packet that P_W serves to its readers.
// It carries everything a transition needs to evaluate or differentiate the spline.
// T4 reads it to compute phi(x) on the forward pass.
// T6 reads it to compute the gradient on the backward pass.
type SplineWeights struct {
	Grid    []float64
	Weights []float64
	Order   int
	MinX    float64
	MaxX    float64
}

// WeightReadRequest does X.
type WeightReadRequest struct {
	// ReplyTo is where P_W will send a snapshot of the current SplineWeights.
	ReplyTo chan *SplineWeights
	// ReplyToLut is where P_W will send a snapshot of the current LutWeights.
	ReplyToLut chan *LutWeights
}

// WeightUpdateRequest is the "write" message T6 sends to P_W after computing
// the gradient. P_W replaces its internal weights and acknowledges.
type WeightUpdateRequest struct {
	NewWeights    []float64
	NewLutWeights []int32
	// IsLut specifies if the NewWeights / NewLutWeights are for LUT bins instead of B-spline control points.
	IsLut bool
	// ReplyTo receives 'true' once P_W has committed the update.
	ReplyTo chan bool
}

// GradientDeltaRequest represents the raw gradient for an entire IO chunk.
// Resides in the P_GradDelta place. Emitted by BackpropEdgeTransition.
// RawGrads contains the SUM (not average) of dL/dw across all samples in the IO chunk.
// T_BatchUpdateTransition divides by the true total sample count when averaging.
type GradientDeltaRequest struct {
	TraceID    uint64
	RawGrads   []float64 // Sum of dL/dw across the IO chunk
	SampleSize int       // Number of samples (B) in this IO chunk
	SampleLoss float64   // The loss for this specific data point/chunk
	IsLut      bool
}

// AveragedGradRequest represents a batched, averaged gradient ready for
// Adam optimisation. Emitted by T_BatchUpdateTransition to P_W_SplineWeightPlace.
type AveragedGradRequest struct {
	Payload GradPayload
	ReplyTo chan bool // Acknowledgement channel
}

// GradientToken carries the upstream gradient ∂L/∂h from layer 2 backprop
// to layer 1 backprop. One token per hidden node per training sample.
// T7_20 and T7_21 produce these. T7_00, T7_01, T7_10, T7_11 consume them.
type GradientToken struct {
	TraceID      uint64
	HiddenIndex  int     // which hidden node this gradient belongs to (0 or 1)
	UpstreamGrad float64 // ∂L/∂h — the gradient flowing back from layer 2
}

// GradientRequest is how layer-1 T7 workers query P_Grad.
// Uses the same two-phase peek/consume pattern as all other places.
type GradientRequest struct {
	TraceID     uint64
	HiddenIndex int
	PeekOnly    bool
	ReplyTo     chan *GradientToken
}

// ---------------------------------------------------------
// PHASE 4: GRID EXTENSION
// ---------------------------------------------------------

// GridExtendRequest tells P_W to replace its internal weights with a new
// finer-grid SplineWeights. Sent by main.go after convergence is detected.
// P_W fits the new weights to the old curve before acknowledging.
type GridExtendRequest struct {
	// NewGridSize is the refined grid size (typically 2x the current size).
	NewGridSize int

	// ReplyTo is where P_W will send the new SplineWeights after fitting.
	// The caller can then use the new weights for subsequent calculations.
	ReplyTo chan SplineWeights
}

// GridReduceRequest tells P_W to replace its internal weights with a coarser-grid
// SplineWeights. Sent by main.go when overfitting is detected.
// P_W re-interpolates the old curve onto the smaller grid using Greville abscissae.
type GridReduceRequest struct {
	NewGridSize int
	ReplyTo     chan SplineWeights
}
