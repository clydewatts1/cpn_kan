package main

import "testing"

func TestSumStrategy_Identity(t *testing.T) {
	s := SumStrategy[float64]{}
	if got := s.Identity(); got != 0.0 {
		t.Errorf("Identity() = %v, want 0.0", got)
	}
}

func TestSumStrategy_Combine(t *testing.T) {
	s := SumStrategy[float64]{}
	cases := []struct {
		partial, contribution, want float64
	}{
		{0.0, 0.0, 0.0},
		{0.0, 1.5, 1.5},
		{1.0, 2.0, 3.0},
		{-1.5, 0.5, -1.0},
	}
	for _, c := range cases {
		if got := s.Combine(c.partial, c.contribution); got != c.want {
			t.Errorf("Combine(%v, %v) = %v, want %v",
				c.partial, c.contribution, got, c.want)
		}
	}
}

func TestSumStrategy_FinaliseIsIdentity(t *testing.T) {
	s := SumStrategy[float64]{}
	cases := []struct {
		partial   float64
		numInputs int
	}{
		{0.0, 1},
		{5.0, 3},
		{-2.5, 7},
	}
	for _, c := range cases {
		if got := s.Finalise(c.partial, c.numInputs); got != c.partial {
			t.Errorf("Finalise(%v, %v) = %v, want %v (identity)",
				c.partial, c.numInputs, got, c.partial)
		}
	}
}

func TestSumStrategy_Float32(t *testing.T) {
	// Verify the generic interface works with float32.
	s := SumStrategy[float32]{}
	if got := s.Identity(); got != 0.0 {
		t.Errorf("float32 Identity() = %v, want 0.0", got)
	}
	if got := s.Combine(1.5, 2.5); got != 4.0 {
		t.Errorf("float32 Combine(1.5, 2.5) = %v, want 4.0", got)
	}
}
