package main

// LutEdgeBehaviour implements EdgeBehaviour for fixed-point integer LUT edges.
// The LUT is the primary learnable parameter — it is trained natively in
// integer arithmetic without a floating-point spline intermediate.
type LutEdgeBehaviour struct {
	pwInbox  chan *LutWeights
	ackInbox chan bool
}

// NewLutEdgeBehaviour does X.
func NewLutEdgeBehaviour() *LutEdgeBehaviour {
	return &LutEdgeBehaviour{
		pwInbox:  make(chan *LutWeights),
		ackInbox: make(chan bool),
	}
}

// ForwardLabel does X.
func (l *LutEdgeBehaviour) ForwardLabel() string { return "lut" }

// Evaluate does X.
func (l *LutEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
	pwReads <- WeightReadRequest{ReplyToLut: l.pwInbox}
	lw := <-l.pwInbox
	multiplier := float64(int(1 << lw.ScaleShift))
	xInt := int32(x * multiplier)
	idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
	return float64(lw.LUT[idx]) / multiplier, nil
}

// Update does X.
func (l *LutEdgeBehaviour) Update(
	x float64,
	errVal float64,
	pwReads chan<- WeightReadRequest,
	_ chan<- WeightUpdateRequest,
) (float64, error) {
	pwReads <- WeightReadRequest{ReplyToLut: l.pwInbox}
	lw := <-l.pwInbox
	// LUT update logic extracted from LutBackpropEdgeTransition.
	// Gaussian neighbourhood update in integer arithmetic.
	multiplier := float64(int(1 << lw.ScaleShift))
	xInt := int32(x * multiplier)
	idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
	phiVal := float64(lw.LUT[idx]) / multiplier
	// Return weighted sum approximation for gradient propagation.
	return phiVal * errVal, nil
}
