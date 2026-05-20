package main

import (
	"fmt"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

type BlueprintConfig struct {
	Name        string `yaml:"name"`
	Description string `yaml:"description"`
	Version     string `yaml:"version"`
}

type NetworkConfig struct {
	Layers []int `yaml:"layers"`
}

type SplineConfig struct {
	GridSize    int `yaml:"grid_size"`
	Order       int `yaml:"order"`
	MaxGridSize int `yaml:"max_grid_size"`
}

type TrainingConfig struct {
	LearningRate   float64 `yaml:"learning_rate"`
	MaxCycles      int     `yaml:"max_cycles"`
	MinCycles      int     `yaml:"min_cycles"`
	ConvergenceEps float64 `yaml:"convergence_eps"`
}

type DataConfig struct {
	Train     string `yaml:"train"`
	Test      string `yaml:"test"`
	Normalise bool   `yaml:"normalise"`
}

type OutputConfig struct {
	ResultsDir  string `yaml:"results_dir"`
	SaveWeights bool   `yaml:"save_weights"`
	SaveHistory bool   `yaml:"save_history"`
	Prefix      string `yaml:"prefix"`
}

type SupervisorConfig struct {
	Enabled    bool    `yaml:"enabled"`
	LRMin      float64 `yaml:"lr_min"`
	LRMax      float64 `yaml:"lr_max"`
	WindowSize int     `yaml:"window_size"`
}

type Config struct {
	Blueprint  BlueprintConfig  `yaml:"blueprint"`
	Network    NetworkConfig    `yaml:"network"`
	Splines    SplineConfig     `yaml:"splines"`
	Training   TrainingConfig   `yaml:"training"`
	Data       DataConfig       `yaml:"data"`
	Output     OutputConfig     `yaml:"output"`
	Supervisor SupervisorConfig `yaml:"supervisor"`
}

func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot read config file %q: %w\nHint: create network_config.yaml in the project root or use --config <path>", path, err)
	}
	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("invalid YAML in %q: %w", path, err)
	}
	if err := validateConfig(&cfg); err != nil {
		return nil, fmt.Errorf("config validation failed: %w", err)
	}
	return &cfg, nil
}

func validateConfig(cfg *Config) error {
	if len(cfg.Network.Layers) < 2 {
		return fmt.Errorf("network.layers must have at least 2 entries (input and output), got %d", len(cfg.Network.Layers))
	}
	for i, l := range cfg.Network.Layers {
		if l < 1 {
			return fmt.Errorf("network.layers[%d] must be >= 1, got %d", i, l)
		}
	}
	if cfg.Splines.GridSize < 1 {
		return fmt.Errorf("splines.grid_size must be >= 1, got %d", cfg.Splines.GridSize)
	}
	if cfg.Splines.Order < 1 {
		return fmt.Errorf("splines.order must be >= 1, got %d", cfg.Splines.Order)
	}
	if cfg.Splines.MaxGridSize < cfg.Splines.GridSize {
		return fmt.Errorf("splines.max_grid_size (%d) must be >= grid_size (%d)", cfg.Splines.MaxGridSize, cfg.Splines.GridSize)
	}
	if cfg.Training.LearningRate <= 0 {
		return fmt.Errorf("training.learning_rate must be > 0, got %f", cfg.Training.LearningRate)
	}
	if cfg.Training.MaxCycles < cfg.Training.MinCycles {
		return fmt.Errorf("training.max_cycles (%d) must be >= min_cycles (%d)", cfg.Training.MaxCycles, cfg.Training.MinCycles)
	}
	if cfg.Data.Train == "" {
		return fmt.Errorf("data.train must specify a CSV file path")
	}
	if cfg.Output.ResultsDir == "" {
		return fmt.Errorf("output.results_dir must not be empty")
	}
	if cfg.Blueprint.Name == "" {
		return fmt.Errorf("blueprint.name must not be empty")
	}
	return nil
}

// resolvePrefix returns the actual file prefix to use based on the config.
// "default" -> blueprint name
// "timestamp" -> YYYYMMDD_HHMMSS
// "none" or "" -> empty string
// anything else -> used literally
func resolvePrefix(cfg *Config) string {
	switch cfg.Output.Prefix {
	case "default", "":
		return cfg.Blueprint.Name
	case "timestamp":
		return time.Now().Format("20060102_150405")
	case "none":
		return ""
	default:
		return cfg.Output.Prefix
	}
}
