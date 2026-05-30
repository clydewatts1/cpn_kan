package main

// Numeric constrains aggregation to floating-point types.
// Currently used with float64 throughout the codebase; float32 is
// declared here so future quantisation work can use the same interface.
type Numeric interface {
	~float32 | ~float64
}

// AggregationStrategy defines how per-feature contributions are combined
// into a single hidden-node activation in the FanInAggregator transition.
//
// Implementations are stateless or carry only configuration data
// (constants, hyperparameters). All per-BatchID accumulation state is
// held by the transition, not the strategy — a single strategy value
// can be safely shared across many transition goroutines.
//
// See SESSION_C_1_DESIGN.md Section 4.3 for the design rationale and
// Section 4.9 for documented future work (FinaliseDerivative).
type AggregationStrategy[T Numeric] interface {
	// Identity returns the seed value for an empty accumulator.
	// Examples: 0 for sum, 1 for product, -Inf for max.
	Identity() T

	// Combine merges the running partial with one new contribution.
	// Called numInputs times per BatchID: first call combines Identity()
	// with the first contribution, subsequent calls combine the running
	// partial with each next contribution.
	Combine(partial, contribution T) T

	// Finalise is called once when all numInputs contributions have
	// arrived for a BatchID. For sum/product/max this is the identity
	// function. For mean, it divides by numInputs. For activated
	// aggregators (future work — see RESEARCH_LOG.md), this is where
	// the activation is applied.
	Finalise(partial T, numInputs int) T
}
