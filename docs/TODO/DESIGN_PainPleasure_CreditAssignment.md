# TODO: Pain/Pleasure Signal — Feature-Scoped Credit Assignment
> **Status:** Backlog — implement after batch refactor is stable.
> **Scope:** Configurable alternative path alongside existing backprop. No removal of existing machinery.

---

## Problem Statement
In real-time or unsupervised scenarios the true target `Y` may not be known. A scalar pain/pleasure
signal `∈ [-1.0, 1.0]` delivered by an external actor replaces the loss-derived gradient. The update
must be *selective* — only weight places causally linked to the features that drove the outcome
should be updated, and the influence should decay with layer depth.

---

## New Type: `PainPleasureToken`

```go
type PainPleasureToken struct {
    Signal         float64 // -1.0 pain → +1.0 pleasure
    SourceFeatures []int   // e.g. [2] for X3 only, [0,2] for X1+X3
    TraceID        uint64
}
```

Delivered via a new channel on `P_Loss` alongside the existing loss path — gated by a config flag.

---

## Config Flag

```yaml
training:
  credit_mode: "backprop"   # "backprop" (default) | "pain_pleasure"
  pp_layer_decay: 0.9       # decay factor per layer depth
  pp_relevance:  "proportional" # "binary" | "proportional" | "exclusive"
```

No structural changes to existing backprop path. The flag selects which update channel
`P_W_SplineWeightPlace` listens on.

---

## Relevance Calculation (inside `P_W_SplineWeightPlace`)

Each weight place already knows its `FeatureIndices` from the edge that feeds it.

```
overlap    = len(intersection(edge.FeatureIndices, token.SourceFeatures))
relevance  = overlap / len(edge.FeatureIndices)   // proportional mode
decay      = pp_layer_decay ^ layer_depth
finalDelta = token.Signal * relevance * decay * learningRate
```

| Relevance Mode | `[X1,X3]` edge, X3 signal | `[X1,X2]` edge, X3 signal |
|---|---|---|
| Binary | 1.0 | 0.0 |
| Proportional | 0.5 | 0.0 |
| Exclusive | 0.0 | 0.0 |

Recommended default: **proportional** — stable under noisy real-time signals.

---

## Weight Update (B-Spline path)

```go
// Only basis functions with non-trivial activation are updated (eligibility)
for i, w := range sw.Weights {
    bVal := basisFunction(i, sw.Order, x, sw.Grid)
    if math.Abs(bVal) > 1e-6 {
        sw.Weights[i] += finalDelta * bVal
    }
}
```

## Weight Update (LUT path)

```go
// O(1) — only the active bin is touched
activeIndex := GetLutIndex(xScaled, lw.MinX, lw.MaxX, lw.NumBins)
lw.LUT[activeIndex] += int32(math.Round(finalDelta * float64(1<<lw.ScaleShift)))
```

---

## Actor Message Flow

```
External signal source
        │
        ▼
 PainPleasureChan ──► P_Loss (new input channel, config-gated)
        │
        ▼
 PainPleasureToken (broadcast)
        │
   ┌────┴─────────────────────┐
   ▼                          ▼
P_W (layer 2 edges)      P_W (layer 1 edges)
relevance check           relevance check
decay = 0.9^2             decay = 0.9^1
update if relevant        update if relevant
```

No reverse topological traversal. No `GradientToken`. No `P_Grad_GradientPlace` involvement.
Fully lock-free end-to-end.

---

## Implementation Checklist

- [ ] Add `PainPleasureToken` to `core_structures.go`
- [ ] Add `credit_mode`, `pp_layer_decay`, `pp_relevance` to `config.go` + YAML schema
- [ ] Add `PainPleasureChan chan PainPleasureToken` to `P_Loss` actor, gated by config
- [ ] Add relevance + decay logic to `P_W_SplineWeightPlace` (both spline and LUT branches)
- [ ] Add `layer_depth int` field to weight place initialisation (set from `main.go` wiring)
- [ ] Benchmark against existing backprop results on `f1_additive` first (baseline validation)
- [ ] Extend to `f8_compositional` to test multi-feature partial relevance

---

## Dependency
> **Blocked by:** Batch refactor (`TraceID` scheme — encode `batchID << 32 | sampleIndex`
> before starting this work to avoid cross-batch token collisions at synchronisation places).
