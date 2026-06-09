package main

// payloads.go — concrete payload types for Token[T].
//
// Each payload lives entirely inside Token[T].Payload. The Token wrapper
// carries BatchID and TraceIDs uniformly; payloads carry only the domain data
// specific to each leg of the network. This file now contains only typed
// payload structs for the token protocol, as legacy types like KanBatch have been removed.

// ForwardPayload flows through the forward-pass arcs (T1 -> T2 -> P2 ->
// T3 -> S3 -> forward edges -> P_H -> P4).
//
// Layout is consistent across the path:
//
//	X[i] is the input/activation vector for sample i in the batch.
//	Y[i] is the target vector for sample i.
//	FeatureIndices marks which feature this token represents after T3
//	splits a full-vector token into per-feature tokens.
//	nil = full vector (pre-T3).
//	[]int{k} = single feature k (post-T3).
type ForwardPayload struct {
	X              [][]float64
	Y              [][]float64
	FeatureIndices []int
}

// ErrorPayload flows from the loss place to the backprop edges.
// One error vector per sample in the batch.
type ErrorPayload struct {
	Errors [][]float64
}

// GradientPayload flows from layer-2 backprop edges back to layer-1.
// HiddenIndex identifies which hidden node this gradient slice belongs to;
// the layer-1 backprop edge uses this to know which P_H_Vault to read.
type GradientPayload struct {
	HiddenIndex int
	Grads       []float64
}

// AggregatedPayload is what P4 emits after fan-in.
// Predictions and targets are vectors per sample.
type AggregatedPayload struct {
	Predictions [][]float64
	Y           [][]float64
}
