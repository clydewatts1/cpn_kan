package main

// SumStrategy implements traditional KAN fan-in: arithmetic sum of all
// incoming feature contributions, no post-aggregation activation.
// This preserves the behaviour of the original P_H_HiddenPlace actor.
//
// Zero-sized struct — passing it costs nothing.
type SumStrategy[T Numeric] struct{}

// Identity returns the additive identity 0.
func (SumStrategy[T]) Identity() T { return 0 }

// Combine returns partial + contribution.
func (SumStrategy[T]) Combine(p, c T) T { return p + c }

// Finalise returns the partial unchanged — SumStrategy applies no
// post-aggregation activation.
func (SumStrategy[T]) Finalise(p T, _ int) T { return p }
