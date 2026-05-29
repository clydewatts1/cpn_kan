package main

// DataEnvelope remains in place for legacy pre-Phase-4 wiring.
// It coexists with Token[T] during the staged refactor.
type DataEnvelope[T any] struct {
	TraceID  uint64
	Priority int
	Payload  T
}

// DataPlace remains in place for existing P1/T2 batching flow.
// This will be removed in the cleanup phase after migration.
type DataPlace[T any] struct {
	Name     string
	Queue    chan DataEnvelope[T]
	Capacity int
}

// NewDataPlace builds the legacy FIFO wrapper used by existing call sites.
func NewDataPlace[T any](name string, capacity int) *DataPlace[T] {
	return &DataPlace[T]{
		Name:     name,
		Queue:    make(chan DataEnvelope[T], capacity),
		Capacity: capacity,
	}
}

// Put enqueues a legacy DataEnvelope.
func (p *DataPlace[T]) Put(env DataEnvelope[T]) {
	p.Queue <- env
}

// Take dequeues the next legacy DataEnvelope.
func (p *DataPlace[T]) Take() DataEnvelope[T] {
	return <-p.Queue
}
