# TODO

## Now (current focus)
- [ ] Run baseline CPN-KAN experiments on [dataset]
- [ ] File internal IP disclosure with Teradata

## Next (ready to start once Now is done)
- [ ] Polymorphic edge interface refactor
- [ ] StabilityMeter ring buffer in P_W

## Backlog (designed, not started)
- [ ] T_Crystallise v1 — polynomial fit
- [ ] Formula backprop registry
- [ ] CrystalKAN paper draft

## Open questions (need experiments before proceeding)
- [ ] Does mixed plastic/frozen training destabilise remaining edges?
- [ ] Threshold sensitivity — are universal defaults for θ, N, k possible?
- [ ] Premature crystallisation test

## Ideas (not yet designed — do not start)
- [ ] T_Crystallise as a learned policy (paper 3)
- [ ] Recurrent/cyclic CPN topology validation
- [ ] In-database Vantage deployment path for LUT edges

## Backlog
- [ ] PassThroughEdge implementation (trivial once interface exists)
- [ ] RandomnessScore calculation in StabilityMeter
- [ ] P_Prune place and T_Prune transition
- [ ] Mutual exclusion guard: edge cannot fire to both P_Crystal and P_Prune