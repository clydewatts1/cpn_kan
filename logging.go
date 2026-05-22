package main

import "fmt"

// Educational Comment for Beginner Go Programmers:
// In Go, variables defined at the package level (outside of any function) are accessible
// by all files belonging to the same package (in this case, "package main").
// We define `verbose` here as a package-level boolean variable. This means any other file 
// in the project (like main.go, or any transitions and places) can read and write to this variable.
// This allows us to control the logging verbosity globally without passing a configuration object everywhere.
var verbose bool

// logf prints a formatted message to standard output using fmt.Printf,
// but only if the global `verbose` setting is enabled.
//
// Educational Comment for Beginner Go Programmers:
// The `...any` syntax denotes a "variadic parameter" in Go.
// This means the function can accept zero or more arguments of any type.
// It is equivalent to interface{} in older Go versions, allowing us to pass arbitrary types
// to `fmt.Printf` just like we would normally.
func logf(format string, args ...any) {
	if verbose {
		fmt.Printf(format, args...)
	}
}

// logln prints a message followed by a newline to standard output using fmt.Println,
// but only if the global `verbose` setting is enabled.
//
// Educational Comment for Beginner Go Programmers:
// Variadic parameters (like `args ...any`) are internally represented as a slice of `any` values.
// By calling `fmt.Println(args...)`, we use the "splat" or unpack operator (`...`) to pass the individual
// elements of the slice as arguments to fmt.Println.
func logln(args ...any) {
	if verbose {
		fmt.Println(args...)
	}
}
