package main

// payloads_legacy.go preserves KanBatch during the staged refactor.
//
// This compatibility type is scheduled for deletion in Phase 13 after all
// call sites stop using the legacy batch token shape.
type KanBatch struct {
	X          [][]float64
	Y          []float64
	BatchCount int
}
