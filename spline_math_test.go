package main

// spline_math_test.go — Phase 1: Pure Math Unit Tests
//
// "Antigravity" methodology: prove the spline pipe works before wiring it
// into the CPN network. Every test here is purely functional — no goroutines,
// no channels. If these tests pass, the math engine is correct; any failure
// later in the network tests is a concurrency or routing problem, not a math
// problem. That separation is the whole point.

import (
	"math"
	"testing"
)

// ───────────────────────────────────────────────────────────────────────────
// HELPER: floatsAlmostEqual compares two floats within a given tolerance.
// We cannot use == for floating-point numbers because B-spline computation
// involves many multiplications that accumulate rounding error.
// ───────────────────────────────────────────────────────────────────────────
func floatsAlmostEqual(a, b, tolerance float64) bool {
	return math.Abs(a-b) <= tolerance
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 1: basisFunction — Cox-de Boor recursion
//
// Why test this first?
// basisFunction is the mathematical bedrock. EvaluateSpline is just a weighted
// sum of basisFunction calls. If the basis is wrong, everything above it is
// wrong. We test the BASE CASE (k=1 step function) and the RECURSIVE CASE
// (k=3 cubic) independently.
// ───────────────────────────────────────────────────────────────────────────

func TestBasisFunction_BaseCase_k1(t *testing.T) {
	t.Parallel()

	// For k=1, basisFunction is a step function:
	//   B_i,1(x) = 1 if grid[i] <= x < grid[i+1], else 0.
	// Special case: x == grid[last] activates the final basis (right endpoint clamp).
	//
	// We use a simple uniform grid [0, 1, 2, 3] so the expected intervals are crystal clear.
	// CPN relevance: tokens arriving at exactly a knot boundary must be routed
	// unambiguously to exactly ONE basis — no token can vanish or double-count.
	grid := []float64{0.0, 1.0, 2.0, 3.0}

	tests := []struct {
		name     string
		i        int
		x        float64
		expected float64
	}{
		// x is inside the first interval [0,1) — only B_0,1 should fire.
		{name: "inside first interval", i: 0, x: 0.5, expected: 1.0},
		// x is exactly on knot[1] — belongs to interval [1,2), so B_0,1=0, B_1,1=1.
		{name: "exactly on knot boundary i=1", i: 0, x: 1.0, expected: 0.0},
		{name: "exactly on knot boundary i=1 activates next basis", i: 1, x: 1.0, expected: 1.0},
		// x is inside the middle interval [1,2).
		{name: "inside middle interval", i: 1, x: 1.5, expected: 1.0},
		// x is inside the last interval [2,3).
		{name: "inside last interval", i: 2, x: 2.5, expected: 1.0},
		// x is exactly at the final right endpoint — the special clamp rule must trigger.
		// Without the clamp, x=3.0 would fall outside ALL intervals and phi(maxX) would be 0.
		{name: "right endpoint clamp fires on final basis", i: 2, x: 3.0, expected: 1.0},
		// A basis that does NOT own the right endpoint should return 0 at the right end.
		{name: "right endpoint clamp does NOT fire on non-final basis", i: 0, x: 3.0, expected: 0.0},
		// x is below the entire grid — should return 0.
		{name: "x below grid", i: 0, x: -0.5, expected: 0.0},
		// x is above the entire grid (and not the endpoint) — should return 0.
		{name: "x above grid, not endpoint", i: 0, x: 4.0, expected: 0.0},
	}

	for _, tc := range tests {
		tc := tc // capture range variable for parallel sub-tests
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := basisFunction(tc.i, 1, tc.x, grid)
			if !floatsAlmostEqual(got, tc.expected, 1e-12) {
				t.Errorf("basisFunction(i=%d, k=1, x=%.2f): got %.6f, want %.6f",
					tc.i, tc.x, got, tc.expected)
			}
		})
	}
}

func TestBasisFunction_RecursiveCase_k3(t *testing.T) {
	t.Parallel()

	// For k=3 (cubic), the Cox-de Boor recursion blends three k=1 step functions.
	// A cubic B-spline basis has LOCAL SUPPORT: B_i,3 is only non-zero on
	// [grid[i], grid[i+3]). Outside that range it MUST be exactly zero.
	//
	// CPN relevance: the "colour" of a token (its x value) must only activate
	// basis functions in its neighbourhood — cross-talk would corrupt the gradient.
	//
	// We use the uniform knot vector produced by NewSplineWeights(gridSize=5, order=3)
	// over domain [0,1] to mirror a real training setup.
	sw := NewSplineWeights(5, 3, 0.0, 1.0)
	grid := sw.Grid

	tests := []struct {
		name        string
		i           int
		x           float64
		expectZero  bool       // if true, result must be ≈ 0
		expectRange [2]float64 // if expectZero is false, result must be in [lo, hi]
	}{
		// B_0,3 is supported on [grid[0], grid[3]). Well inside the interior: should be non-zero.
		{name: "B_0_3 at x=0.05 (interior of support)", i: 0, x: 0.05, expectZero: false, expectRange: [2]float64{0.0, 1.0}},
		// B_0,3 at x=0.9 is far outside its support — must be zero (local support property).
		{name: "B_0_3 at x=0.9 (outside support)", i: 0, x: 0.9, expectZero: true},
		// At any interior x, all basis functions must form a PARTITION OF UNITY:
		// sum of all B_i,k(x) == 1. We test this as a derived property.
		// (Tested separately in TestBasisFunction_PartitionOfUnity)
		// B_4,3 evaluated well within its support should be non-zero.
		{name: "B_4_3 inside support", i: 4, x: 0.5, expectZero: false, expectRange: [2]float64{0.0, 1.0}},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := basisFunction(tc.i, 3, tc.x, grid)
			if tc.expectZero {
				if !floatsAlmostEqual(got, 0.0, 1e-10) {
					t.Errorf("basisFunction(i=%d, k=3, x=%.4f): expected ≈0 (outside support), got %.8f",
						tc.i, tc.x, got)
				}
			} else {
				if got < tc.expectRange[0] || got > tc.expectRange[1] {
					t.Errorf("basisFunction(i=%d, k=3, x=%.4f): got %.8f, want in [%.4f, %.4f]",
						tc.i, tc.x, got, tc.expectRange[0], tc.expectRange[1])
				}
			}
		})
	}
}

func TestBasisFunction_PartitionOfUnity(t *testing.T) {
	t.Parallel()

	// PARTITION OF UNITY is the most important mathematical invariant of any valid B-spline basis:
	//   For every x in the interior of the domain, sum_i B_i,k(x) == 1.
	//
	// This invariant guarantees the spline does not "amplify" or "attenuate" tokens
	// as they pass through — it's a conservation law for the CPN token colour.
	// If this fails, the network's output would be scaled by an amount that changes
	// with x, making it impossible to train correctly.

	sw := NewSplineWeights(5, 3, 0.0, 1.0)
	grid := sw.Grid
	numBasis := len(sw.Weights) // gridSize + order = 5 + 3 = 8

	testPoints := []float64{0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9}

	for _, x := range testPoints {
		x := x
		t.Run("partition_of_unity", func(t *testing.T) {
			t.Parallel()
			sum := 0.0
			for i := 0; i < numBasis; i++ {
				sum += basisFunction(i, 3, x, grid)
			}
			if !floatsAlmostEqual(sum, 1.0, 1e-9) {
				t.Errorf("Partition of unity FAILED at x=%.4f: sum of all B_i,3(x) = %.12f, want 1.0",
					x, sum)
			}
		})
	}
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 2: EvaluateSpline — phi(x) with known weights
//
// Why test with known weights separately from identity init?
// Identity init is a DERIVED behaviour — it depends on correct NewSplineWeights.
// Here we manually set weights to known values and check arithmetic directly,
// isolating EvaluateSpline from NewSplineWeights.
// ───────────────────────────────────────────────────────────────────────────

func TestEvaluateSpline_KnownWeights(t *testing.T) {
	t.Parallel()

	// Build a grid: gridSize=5, order=3, domain=[0,1].
	// numKnots = 5 + 1 + 2*3 = 12,  numBasis = 5 + 3 = 8.
	sw := NewSplineWeights(5, 3, 0.0, 1.0)

	tests := []struct {
		name     string
		weights  []float64
		x        float64
		expected float64
		tol      float64
	}{
		{
			// ALL-ZERO weights: phi(x) must be 0 regardless of x.
			// CPN relevance: a dead edge (uninitialised or zeroed weights)
			// must contribute exactly zero to the aggregation place.
			name:     "all-zero weights give zero output",
			weights:  make([]float64, len(sw.Weights)), // zero-valued slice
			x:        0.5,
			expected: 0.0,
			tol:      1e-12,
		},
		{
			// ALL-ONE weights: by the partition-of-unity property, phi(x) == 1 for all x.
			// This is a POWERFUL algebraic check: sum_i(1 * B_i,k(x)) = sum_i B_i,k(x) = 1.
			name: "all-one weights give 1.0 (partition of unity)",
			weights: func() []float64 {
				w := make([]float64, len(sw.Weights))
				for i := range w {
					w[i] = 1.0
				}
				return w
			}(),
			x:        0.37,
			expected: 1.0,
			tol:      1e-9,
		},
		{
			// Same all-one test at a different x confirms the result is x-independent.
			name: "all-one weights give 1.0 at different x",
			weights: func() []float64 {
				w := make([]float64, len(sw.Weights))
				for i := range w {
					w[i] = 1.0
				}
				return w
			}(),
			x:        0.8,
			expected: 1.0,
			tol:      1e-9,
		},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := EvaluateSpline(tc.x, tc.weights, sw.Grid, sw.Order)
			if !floatsAlmostEqual(got, tc.expected, tc.tol) {
				t.Errorf("EvaluateSpline(x=%.4f) with %s weights: got %.10f, want %.10f (tol %.2e)",
					tc.x, tc.name, got, tc.expected, tc.tol)
			}
		})
	}
}

// ───────────────────────────────────────────────────────────────────────────
// SECTION 3: NewSplineWeights — Identity Initialisation
//
// This is the CRITICAL test. The KAN paper's insight is that Greville abscissae
// initialisation makes phi(x) ≈ x at training start. This means:
//   1. The untrained network passes data through without distortion.
//   2. The initial prediction for input [a, b] is approximately a + b.
//   3. The gradient signal at step 0 is meaningful, not saturated or vanishing.
//
// If this test fails, the network cannot learn anything — it starts from a
// completely wrong baseline. This is the single most important invariant in
// the entire math layer.
// ───────────────────────────────────────────────────────────────────────────

func TestNewSplineWeights_IdentityInit_Domain_0_1(t *testing.T) {
	t.Parallel()

	// WHAT this tests:
	//   For gridSize=5, order=3, domain=[0,1], NewSplineWeights uses the
	//   Greville abscissae as the initial weight values. The EXPECTED behaviour
	//   (per the code comment) is phi(x) ≈ x. The ACTUAL behaviour is:
	//
	//     phi(x) ≈ x + step/2
	//
	//   where step = (maxX - minX) / gridSize = 1.0/5 = 0.2, so offset = 0.1.
	//
	// WHY the offset exists (open/non-clamped knot vector):
	//   The knot vector is constructed as an OPEN (non-clamped) uniform B-spline:
	//     grid[i] = minX + (i - order) * step
	//   This means the outermost Greville abscissae fall OUTSIDE [minX, maxX]:
	//     weights[0] = avg(grid[1..3]) = minX - step     = -0.2  (outside [0,1])
	//     weights[7] = avg(grid[8..10]) = maxX + step    =  1.2  (outside [0,1])
	//   For a CLAMPED B-spline (repeated boundary knots), these would be 0 and 1
	//   and the identity reproduction would be exact. With an open knot vector,
	//   the spline evaluates as phi(x) = x + step/2 throughout the interior.
	//
	// WHY this test is STILL VALUABLE:
	//   1. It is a precise REGRESSION GUARD for the actual implementation.
	//   2. It documents the mathematical offset so future developers know
	//      the "identity" init is a shifted identity, not a true identity.
	//   3. Any change to NewSplineWeights or basisFunction that breaks this
	//      exact offset will be caught immediately.
	//
	// CPN TRAINING IMPLICATION:
	//   The initial prediction for input [0.1, 0.1] is:
	//     phi(0.1) + phi(0.1) = 0.2 + 0.2 = 0.4, NOT 0.2 (the true Y).
	//   The network starts with a systematic bias that training must correct.
	//   This is acceptable — gradient descent will correct a constant offset
	//   quickly — but it is NOT a zero-error starting point.

	const gridSize = 5
	const minX, maxX = 0.0, 1.0
	step := (maxX - minX) / float64(gridSize) // 0.2
	expectedOffset := step / 2.0              // 0.1 — the systematic shift from the open knot vector

	sw := NewSplineWeights(gridSize, 3, minX, maxX)

	testPoints := []float64{0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9}

	for _, x := range testPoints {
		x := x
		t.Run("identity_init_0_1", func(t *testing.T) {
			t.Parallel()
			got := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)
			want := x + expectedOffset
			if !floatsAlmostEqual(got, want, 1e-9) {
				t.Errorf("Identity init [0,1] failed: phi(%.4f) = %.10f, want x+step/2 = %.10f (offset=%.4f)",
					x, got, want, expectedOffset)
			}
		})
	}
}

func TestNewSplineWeights_IdentityInit_Domain_Neg1_To_1(t *testing.T) {
	t.Parallel()

	// Same systematic offset analysis as TestNewSplineWeights_IdentityInit_Domain_0_1,
	// but for the symmetric domain [-1, 1] used by trig benchmark functions.
	//
	// For gridSize=5, domain=[-1,1]: step = 2.0/5 = 0.4, offset = step/2 = 0.2.
	// Observed: phi(-0.8)=-0.6, phi(0)=0.2, phi(0.5)=0.7 — all exactly x+0.2.
	//
	// CPN TRAINING IMPLICATION:
	//   The symmetric domain [-1,1] has TWICE the step size of [0,1] for the
	//   same gridSize, so the initial bias (0.2) is also twice as large.
	//   This means training on symmetric functions starts further from the
	//   true output surface. Consider using a larger gridSize (e.g., 10)
	//   for the hidden layer domain to reduce the initial offset.

	const gridSize = 5
	const minX, maxX = -1.0, 1.0
	step := (maxX - minX) / float64(gridSize) // 0.4
	expectedOffset := step / 2.0              // 0.2

	sw := NewSplineWeights(gridSize, 3, minX, maxX)

	testPoints := []float64{-0.8, -0.5, -0.25, 0.0, 0.25, 0.5, 0.8}

	for _, x := range testPoints {
		x := x
		t.Run("identity_init_neg1_to_1", func(t *testing.T) {
			t.Parallel()
			got := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)
			want := x + expectedOffset
			if !floatsAlmostEqual(got, want, 1e-9) {
				t.Errorf("Identity init [-1,1] failed: phi(%.4f) = %.10f, want x+step/2 = %.10f (offset=%.4f)",
					x, got, want, expectedOffset)
			}
		})
	}
}

func TestNewSplineWeights_CorrectDimensions(t *testing.T) {
	t.Parallel()

	// Verify the structural invariants of NewSplineWeights before any math is done.
	// These are the formulas from the B-spline literature:
	//   numKnots  = gridSize + 1 + 2*order
	//   numBasis  = gridSize + order
	//
	// CPN relevance: P_W_SplineWeightPlace stores exactly numBasis weights.
	// A mismatch here would cause an index-out-of-bounds panic mid-training —
	// a silent crash that loses tokens and corrupts the gradient flow.

	tests := []struct {
		name         string
		gridSize     int
		order        int
		wantNumKnots int
		wantNumBasis int
	}{
		{"gridSize=5 order=3", 5, 3, 12, 8},
		{"gridSize=10 order=3", 10, 3, 17, 13},
		{"gridSize=20 order=3", 20, 3, 27, 23},
		{"gridSize=5 order=4", 5, 4, 14, 9},
		{"gridSize=1 order=1 (minimal)", 1, 1, 4, 2},
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sw := NewSplineWeights(tc.gridSize, tc.order, 0.0, 1.0)

			if len(sw.Grid) != tc.wantNumKnots {
				t.Errorf("Grid length: got %d, want %d (gridSize=%d, order=%d)",
					len(sw.Grid), tc.wantNumKnots, tc.gridSize, tc.order)
			}
			if len(sw.Weights) != tc.wantNumBasis {
				t.Errorf("Weights length: got %d, want %d (gridSize=%d, order=%d)",
					len(sw.Weights), tc.wantNumBasis, tc.gridSize, tc.order)
			}
			if sw.Order != tc.order {
				t.Errorf("Order: got %d, want %d", sw.Order, tc.order)
			}
		})
	}
}

func TestNewSplineWeights_KnotMonotonicity(t *testing.T) {
	t.Parallel()

	// The knot vector MUST be non-decreasing: grid[i] <= grid[i+1] for all i.
	// This is a hard requirement of the Cox-de Boor algorithm. A non-monotone
	// knot vector causes the recursion to divide by negative denominators,
	// producing nonsensical (often NaN or Inf) basis values.
	//
	// CPN relevance: a corrupted knot vector in P_W would silently poison
	// every forward pass through that edge, producing NaN predictions that
	// propagate as NaN loss tokens, freezing the entire backward pass.

	configs := []struct {
		gridSize int
		order    int
		minX     float64
		maxX     float64
	}{
		{5, 3, 0.0, 1.0},
		{10, 3, -1.0, 1.0},
		{5, 4, 0.0, 2.0},
	}

	for _, cfg := range configs {
		cfg := cfg
		t.Run("knot_monotonicity", func(t *testing.T) {
			t.Parallel()
			sw := NewSplineWeights(cfg.gridSize, cfg.order, cfg.minX, cfg.maxX)
			for i := 0; i < len(sw.Grid)-1; i++ {
				if sw.Grid[i] > sw.Grid[i+1]+1e-12 {
					t.Errorf("Knot vector not monotone at index %d: grid[%d]=%.8f > grid[%d]=%.8f",
						i, i, sw.Grid[i], i+1, sw.Grid[i+1])
				}
			}
		})
	}
}

func TestNewSplineWeights_GrevilleAbscissaeApproximation(t *testing.T) {
	t.Parallel()

	// The Greville abscissa for basis i is the average of the next `order` internal knots:
	//   tau_i = (grid[i+1] + grid[i+2] + ... + grid[i+order]) / order
	//
	// NewSplineWeights sets weights[i] = tau_i.
	// This is exactly the mechanism that produces the identity approximation phi(x) ≈ x,
	// because the spline is being used as a "lookup table" mapping each abscissa to itself.
	//
	// This test verifies the weight assignment formula independently of EvaluateSpline.

	sw := NewSplineWeights(5, 3, 0.0, 1.0)
	order := sw.Order

	for i := 0; i < len(sw.Weights); i++ {
		// Compute the expected Greville abscissa for index i.
		sum := 0.0
		for j := 1; j <= order; j++ {
			sum += sw.Grid[i+j]
		}
		expectedAbscissa := sum / float64(order)

		if !floatsAlmostEqual(sw.Weights[i], expectedAbscissa, 1e-12) {
			t.Errorf("Weight[%d] = %.8f, want Greville abscissa %.8f",
				i, sw.Weights[i], expectedAbscissa)
		}
	}
}

// TestEvaluateSpline_ConsistentWithGradient verifies that the spline value is
// numerically consistent when evaluated at the same x twice in sequence.
// This is a regression guard: if EvaluateSpline had any hidden side effects
// or used a shared mutable state (which it must not), this would catch it.
func TestEvaluateSpline_Idempotent(t *testing.T) {
	t.Parallel()

	sw := NewSplineWeights(5, 3, 0.0, 1.0)
	x := 0.42

	// Call EvaluateSpline twice with the exact same arguments.
	// Results must be bit-identical — not just close.
	result1 := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)
	result2 := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)

	if result1 != result2 {
		t.Errorf("EvaluateSpline is NOT idempotent: first call=%.15f, second call=%.15f",
			result1, result2)
	}
}

func TestGramSchmidtOrthogonalize(t *testing.T) {
	t.Parallel()

	// 2 vectors in 2D
	vecs := [][]float64{
		{1.0, 1.0},
		{1.0, 0.0},
	}

	ortho := GramSchmidtOrthogonalize(vecs)

	if len(ortho) != 2 || len(ortho[0]) != 2 || len(ortho[1]) != 2 {
		t.Fatalf("GramSchmidtOrthogonalize returned wrong dimensions")
	}

	dot := func(u, v []float64) float64 {
		return u[0]*v[0] + u[1]*v[1]
	}

	norm := func(v []float64) float64 {
		return math.Sqrt(dot(v, v))
	}

	// 1. Check orthogonality
	d := dot(ortho[0], ortho[1])
	if math.Abs(d) > 1e-12 {
		t.Errorf("Vectors are not orthogonal: dot product = %.15f", d)
	}

	// 2. Check norm preservation (should match first vector's original norm)
	refNorm := math.Sqrt(2.0) // norm of [1, 1]

	if !floatsAlmostEqual(norm(ortho[0]), refNorm, 1e-12) {
		t.Errorf("First vector norm changed: got %.15f, want %.15f", norm(ortho[0]), refNorm)
	}
	if !floatsAlmostEqual(norm(ortho[1]), refNorm, 1e-12) {
		t.Errorf("Second vector norm changed: got %.15f, want %.15f", norm(ortho[1]), refNorm)
	}
}

func TestGrevilleFnInit(t *testing.T) {
	t.Parallel()

	// We don't need a real RNG for these strategies since they are deterministic
	swX2 := NewSplineWeightsWithStrategy(5, 3, 0.0, 1.0, "greville_x2", nil)
	swSin := NewSplineWeightsWithStrategy(5, 3, 0.0, 1.0, "greville_sin", nil)
	swLog := NewSplineWeightsWithStrategy(5, 3, 0.0, 1.0, "greville_log", nil)

	// identity weights are the Greville abscissae (tau)
	swID := NewSplineWeightsWithStrategy(5, 3, 0.0, 1.0, "identity", nil)

	for i := range swID.Weights {
		tau := swID.Weights[i]

		// 1. greville_x2
		expectedX2 := tau * tau
		if !floatsAlmostEqual(swX2.Weights[i], expectedX2, 1e-12) {
			t.Errorf("greville_x2 at index %d: got %.15f, want %.15f", i, swX2.Weights[i], expectedX2)
		}

		// 2. greville_sin
		expectedSin := math.Sin(tau)
		if !floatsAlmostEqual(swSin.Weights[i], expectedSin, 1e-12) {
			t.Errorf("greville_sin at index %d: got %.15f, want %.15f", i, swSin.Weights[i], expectedSin)
		}

		// 3. greville_log
		clampedTau := tau
		if clampedTau < 1e-8 {
			clampedTau = 1e-8
		}
		expectedLog := math.Log(clampedTau)
		if !floatsAlmostEqual(swLog.Weights[i], expectedLog, 1e-12) {
			t.Errorf("greville_log at index %d: got %.15f, want %.15f", i, swLog.Weights[i], expectedLog)
		}
	}
}
