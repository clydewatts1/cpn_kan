package main

// NewP1RawDataPlace constructs the P1 ingestion FIFO for forward payload tokens.
func NewP1RawDataPlace(capacity int) *Place[ForwardPayload] {
	place := NewPlace[ForwardPayload]("P1_RawData", capacity)
	logf("[P1: Raw Data Place] Booted. Channel buffer capacity: %d batches.\n", capacity)
	return place
}
