package main

// config_test.go — Testing Configuration & Validation
//
// These tests verify that:
//   1. BatchSize defaults to 256 if not explicitly provided in the blueprint configuration.
//   2. Custom BatchSize values (e.g., 128) are correctly parsed and preserved.
//   3. Non-positive (0 or negative) values fallback to 256.
//   4. BatchFlushMS defaults to 5 when omitted.
//   5. Custom BatchFlushMS values are correctly parsed and preserved.
//
// Educational Comment for Beginner Go Programmers:
// Go's standard library provides a testing framework in the `testing` package.
// Test functions must begin with `Test` and accept a single parameter: `t *testing.T`.
// We use `t.Run` (subtests) or separate test functions to organize scenarios.
// The `os.WriteFile` and `t.TempDir` are used to write and cleanup temporary files during the test run,
// isolating the test execution from any actual files in the repository.

import (
	"os"
	"path/filepath"
	"testing"
)

// TestLoadConfig_BatchSizeDefaults verifies that when the training.batch_size
// configuration field is missing, it correctly defaults to 256.
func TestLoadConfig_BatchSizeDefaults(t *testing.T) {
	// Create a temporary directory for our test configuration file.
	// t.TempDir() returns a unique, absolute path to a temporary folder and
	// automatically deletes it (and all files inside it) when the test finishes.
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "test_config_default.yaml")

	// Minimal valid YAML configuration structure for the KAN-CPN engine.
	// Notice that the "training" section is present, but "batch_size" is omitted.
	yamlContent := []byte(`
blueprint:
  name: test_blueprint
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 10
training:
  learning_rate: 0.001
  max_cycles: 10
  min_cycles: 5
  convergence_eps: 0.01
data:
  train: data_single.csv
output:
  results_dir: results
`)

	// Write the raw bytes to the temporary file path.
	// Mode 0644 gives read/write permission to the owner, and read permission to others.
	err := os.WriteFile(configPath, yamlContent, 0644)
	if err != nil {
		t.Fatalf("Failed to write temporary test configuration: %v", err)
	}

	// Load the configuration using our LoadConfig function defined in config.go.
	cfg, err := LoadConfig(configPath)
	if err != nil {
		t.Fatalf("LoadConfig failed to load a valid configuration: %v", err)
	}

	// Assert that BatchSize is set to the default value of 256.
	expectedBatchSize := 256
	if cfg.Training.BatchSize != expectedBatchSize {
		t.Errorf("Expected BatchSize to default to %d, got %d", expectedBatchSize, cfg.Training.BatchSize)
	}
}

// TestLoadConfig_CustomBatchSize verifies that a custom batch size
// specified in the blueprint YAML is correctly parsed.
func TestLoadConfig_CustomBatchSize(t *testing.T) {
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "test_config_custom.yaml")

	// Minimal YAML with a custom batch size of 128 under the training section.
	yamlContent := []byte(`
blueprint:
  name: test_blueprint
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 10
training:
  learning_rate: 0.001
  max_cycles: 10
  min_cycles: 5
  convergence_eps: 0.01
  batch_size: 128
data:
  train: data_single.csv
output:
  results_dir: results
`)

	err := os.WriteFile(configPath, yamlContent, 0644)
	if err != nil {
		t.Fatalf("Failed to write temporary test configuration: %v", err)
	}

	cfg, err := LoadConfig(configPath)
	if err != nil {
		t.Fatalf("LoadConfig failed: %v", err)
	}

	expectedBatchSize := 128
	if cfg.Training.BatchSize != expectedBatchSize {
		t.Errorf("Expected BatchSize to be %d, got %d", expectedBatchSize, cfg.Training.BatchSize)
	}
}

// TestLoadConfig_InvalidBatchSizeFallback verifies that a negative or zero
// batch size specified in the blueprint YAML falls back to the default of 256.
func TestLoadConfig_InvalidBatchSizeFallback(t *testing.T) {
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "test_config_invalid.yaml")

	// Minimal YAML with an invalid batch size of -50.
	yamlContent := []byte(`
blueprint:
  name: test_blueprint
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 10
training:
  learning_rate: 0.001
  max_cycles: 10
  min_cycles: 5
  convergence_eps: 0.01
  batch_size: -50
data:
  train: data_single.csv
output:
  results_dir: results
`)

	err := os.WriteFile(configPath, yamlContent, 0644)
	if err != nil {
		t.Fatalf("Failed to write temporary test configuration: %v", err)
	}

	cfg, err := LoadConfig(configPath)
	if err != nil {
		t.Fatalf("LoadConfig failed: %v", err)
	}

	expectedBatchSize := 256
	if cfg.Training.BatchSize != expectedBatchSize {
		t.Errorf("Expected BatchSize to fallback to %d, got %d", expectedBatchSize, cfg.Training.BatchSize)
	}
}

func TestLoadConfig_BatchFlushMSDefaults(t *testing.T) {
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "test_config_flush_default.yaml")

	yamlContent := []byte(`
blueprint:
  name: test_blueprint
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 10
training:
  learning_rate: 0.001
  max_cycles: 10
  min_cycles: 5
  convergence_eps: 0.01
data:
  train: data_single.csv
output:
  results_dir: results
`)

	err := os.WriteFile(configPath, yamlContent, 0644)
	if err != nil {
		t.Fatalf("Failed to write temporary test configuration: %v", err)
	}

	cfg, err := LoadConfig(configPath)
	if err != nil {
		t.Fatalf("LoadConfig failed: %v", err)
	}

	if cfg.Training.BatchFlushMS != 5 {
		t.Errorf("Expected BatchFlushMS to default to 5, got %d", cfg.Training.BatchFlushMS)
	}
}

func TestLoadConfig_CustomBatchFlushMS(t *testing.T) {
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "test_config_flush_custom.yaml")

	yamlContent := []byte(`
blueprint:
  name: test_blueprint
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 10
training:
  learning_rate: 0.001
  max_cycles: 10
  min_cycles: 5
  convergence_eps: 0.01
  batch_flush_ms: 12
data:
  train: data_single.csv
output:
  results_dir: results
`)

	err := os.WriteFile(configPath, yamlContent, 0644)
	if err != nil {
		t.Fatalf("Failed to write temporary test configuration: %v", err)
	}

	cfg, err := LoadConfig(configPath)
	if err != nil {
		t.Fatalf("LoadConfig failed: %v", err)
	}

	if cfg.Training.BatchFlushMS != 12 {
		t.Errorf("Expected BatchFlushMS to be 12, got %d", cfg.Training.BatchFlushMS)
	}
}
