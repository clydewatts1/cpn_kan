package main

import (
	"fmt"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

// BlueprintConfig does X.
type BlueprintConfig struct {
	Name        string `yaml:"name"`
	Description string `yaml:"description"`
	Version     string `yaml:"version"`
	Mode        string `yaml:"mode"` // Toggle between "bspline" and "lut"

	// InitStrategy selects how weights are initialised before training begins.
	// Valid values are:
	//   "identity"      (default) — Greville abscissae for B-spline; linear ramp for LUT.
	//                              The network starts as phi(x) ≈ x, a clean warm-start.
	//   "zero"          — All weights set to zero. Fully symmetric starting point.
	//   "random_uniform"— Weights drawn uniformly from [minX, maxX]. High variance start.
	//   "random_normal" — Weights drawn from N(0, sigma) where sigma = domain_span / 4.
	//   "small_noise"   — Identity init plus small additive noise (5% of domain span).
	//                     Breaks symmetry while preserving the linear warm-start.
	InitStrategy string `yaml:"init_strategy"`

	// InitSeed sets the random number generator seed for reproducibility.
	// A value of 0 (the default) means non-deterministic (seeded from the clock).
	// Any non-zero value produces a deterministic, reproducible initialisation.
	InitSeed int64 `yaml:"init_seed"`
}

// NetworkConfig does X.
type NetworkConfig struct {
	Layers []int `yaml:"layers"`
	// Shape is an alias for Layers, allowing developers to define the network structure
	// using either name in their YAML blueprints.
	Shape []int `yaml:"shape"`
}

// SplineConfig does X.
type SplineConfig struct {
	GridSize        int     `yaml:"grid_size"`
	Order           int     `yaml:"order"`
	MaxGridSize     int     `yaml:"max_grid_size"`
	MinGridSize     int     `yaml:"min_grid_size"`
	LRScaleOnExtend float64 `yaml:"lr_scale_on_extend"`
	ReduceThreshold float64 `yaml:"reduce_threshold"`
	GridCooldown    int     `yaml:"grid_cooldown_cycles"`
	// GridCooldownLegacy allows old or shorthand YAML using `grid_cooldown`.
	// We copy it into GridCooldown during validation when grid_cooldown_cycles is absent.
	GridCooldownLegacy int `yaml:"grid_cooldown"`
}

// TrainingConfig does X.
type TrainingConfig struct {
	LearningRate   float64 `yaml:"learning_rate"`
	Optimizer      string  `yaml:"optimizer"`
	MaxCycles      int     `yaml:"max_cycles"`
	MinCycles      int     `yaml:"min_cycles"`
	ConvergenceEps float64 `yaml:"convergence_eps"`
	BatchFlushMS   int     `yaml:"batch_flush_ms"`

	// Verbose controls whether internal CPN place/transition token-level logs
	// and startup initialization logs are printed to stdout.
	//
	// Educational Comment for Beginner Go Programmers:
	// Go uses "struct tags" (enclosed in backticks, like `yaml:"verbose"`) to provide metadata
	// for fields. Libraries like `gopkg.in/yaml.v3` read these tags during unmarshalling to map
	// the YAML field names (which use snake_case) to Go struct fields (which use PascalCase).
	Verbose bool `yaml:"verbose"`

	// BatchSize specifies the size of micro-batches used in the ingestion pipeline.
	//
	// Educational Comment for Beginner Go Programmers:
	// Adding this field allows us to dynamically tune batch size via the YAML configuration file.
	// Struct tag `yaml:"batch_size"` maps the snake_case YAML parameter to our PascalCase Go field.
	BatchSize int `yaml:"batch_size"`
}

// DataConfig holds the data ingestion configuration for a blueprint.
// SourceTransition selects which T1 goroutine fires:
//
//	"T1_LoadCSVTransition" (default, or when field is absent) — reads from CSV files.
//	"T1_LoadFormulaeTransition"                              — generates synthetic data.
type DataConfig struct {
	SourceTransition string `yaml:"source_transition"`

	// Fields for CSV Transition
	Train          string `yaml:"train"`
	Test           string `yaml:"test"`
	TargetColIndex int    `yaml:"target_col_index"`

	// Common Fields
	Normalise bool `yaml:"normalise"`

	// Fields for Formula Transition
	TotalRows int             `yaml:"total_rows"`
	Seed      int64           `yaml:"seed"`
	XSize     int             `yaml:"X_size"`
	YSize     int             `yaml:"Y_size"`
	Formulae  []FormulaConfig `yaml:"formulae"`
}

// FormulaConfig specifies one synthetic target formula for T1_LoadFormulaeTransition.
// Formula is one of: linear, quadratic, trig_sin, multiply, step, gaussian, random, zero, one.
// Parameters supplies the coefficients required by that formula.
type FormulaConfig struct {
	Formula    string    `yaml:"formula"`
	Parameters []float64 `yaml:"parameters"`
}

// OutputConfig does X.
type OutputConfig struct {
	ResultsDir  string `yaml:"results_dir"`
	SaveWeights bool   `yaml:"save_weights"`
	SaveHistory bool   `yaml:"save_history"`
	// Educational Comment for Beginner Go Programmers:
	// We add SaveTest and SaveTrain booleans to configure whether predictions for
	// test and train sets are written to CSV files at the end of training.
	SaveTest  bool   `yaml:"save_test"`
	SaveTrain bool   `yaml:"save_train"`
	Prefix    string `yaml:"prefix"`
}

// SupervisorConfig does X.
type SupervisorConfig struct {
	Enabled    bool    `yaml:"enabled"`
	LRMin      float64 `yaml:"lr_min"`
	LRMax      float64 `yaml:"lr_max"`
	WindowSize int     `yaml:"window_size"`
}

// EdgeOverrideConfig holds optional per-edge overrides.
// A nil pointer means "use the top-level default".
// A non-nil pointer means "use this value for this edge only".
type EdgeOverrideConfig struct {
	GridSize     *int     `yaml:"grid_size"`
	Order        *int     `yaml:"order"`
	MaxGridSize  *int     `yaml:"max_grid_size"`
	MinGridSize  *int     `yaml:"min_grid_size"`
	LearningRate *float64 `yaml:"learning_rate"`
	LutBins      *int     `yaml:"lut_bins"`
	LutMinX      *float64 `yaml:"lut_min_x"`
	LutMaxX      *float64 `yaml:"lut_max_x"`
	InitStrategy *string  `yaml:"init_strategy"`
}

// ResolvedEdgeConfig is the fully merged runtime config for one edge.
// main.go should consume this type rather than raw override pointers.
type ResolvedEdgeConfig struct {
	GridSize     int
	Order        int
	MaxGridSize  int
	MinGridSize  int
	LearningRate float64
	LutBins      int
	LutMinX      *float64
	LutMaxX      *float64
	InitStrategy string
	EdgeID       string
}

// Config does X.
type Config struct {
	Blueprint  BlueprintConfig               `yaml:"blueprint"`
	Network    NetworkConfig                 `yaml:"network"`
	Splines    SplineConfig                  `yaml:"splines"`
	Training   TrainingConfig                `yaml:"training"`
	Data       DataConfig                    `yaml:"data"`
	Output     OutputConfig                  `yaml:"output"`
	Supervisor SupervisorConfig              `yaml:"supervisor"`
	Edges      map[string]EdgeOverrideConfig `yaml:"edges"`
}

// ResolveEdge merges top-level defaults with any per-edge override.
func ResolveEdge(cfg *Config, edgeID string) ResolvedEdgeConfig {
	resolved := ResolvedEdgeConfig{
		GridSize:     cfg.Splines.GridSize,
		Order:        cfg.Splines.Order,
		MaxGridSize:  cfg.Splines.MaxGridSize,
		MinGridSize:  cfg.Splines.MinGridSize,
		LearningRate: cfg.Training.LearningRate,
		InitStrategy: cfg.Blueprint.InitStrategy,
		EdgeID:       edgeID,
	}

	if override, ok := cfg.Edges[edgeID]; ok {
		if override.GridSize != nil {
			resolved.GridSize = *override.GridSize
		}
		if override.Order != nil {
			resolved.Order = *override.Order
		}
		if override.MaxGridSize != nil {
			resolved.MaxGridSize = *override.MaxGridSize
		}
		if override.MinGridSize != nil {
			resolved.MinGridSize = *override.MinGridSize
		}
		if override.LearningRate != nil {
			resolved.LearningRate = *override.LearningRate
		}
		if override.LutBins != nil {
			resolved.LutBins = *override.LutBins
		}
		if override.LutMinX != nil {
			resolved.LutMinX = override.LutMinX
		}
		if override.LutMaxX != nil {
			resolved.LutMaxX = override.LutMaxX
		}
		if override.InitStrategy != nil {
			resolved.InitStrategy = *override.InitStrategy
		}
	}

	return resolved
}

// LoadConfig does X.
func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot read config file %q: %w\nHint: create network_config.yaml in the project root or use --config <path>", path, err)
	}
	// Educational Comment for Beginner Go Programmers:
	// In Go, struct fields default to their zero values (e.g. false for booleans).
	// Since we want `save_test` and `save_train` to default to `true` if they are not
	// specified in the YAML configuration file, we initialize the struct fields to `true`
	// before calling `yaml.Unmarshal`. If the user specifies `save_test: false` in their
	// YAML file, the unmarshaller will overwrite the default `true` with `false`.
	cfg := Config{}
	cfg.Output.SaveTest = true
	cfg.Output.SaveTrain = true
	cfg.Data.TargetColIndex = -1 // Default to -1 (last column)
	cfg.Training.Optimizer = "adam" // Default optimizer

	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("invalid YAML in %q: %w", path, err)
	}
	if err := validateConfig(&cfg); err != nil {
		return nil, fmt.Errorf("config validation failed: %w", err)
	}
	return &cfg, nil
}

func validateConfig(cfg *Config) error {
	// Educational Comment for Beginner Go Programmers:
	// Here we synchronize the `Shape` and `Layers` fields. If a user defines `shape: [2, 5, 10, 1]` in YAML,
	// `cfg.Network.Shape` is populated, but `cfg.Network.Layers` remains empty (nil).
	// To make them completely interchangeable and prevent nil pointer errors downstream, we detect
	// which slice was loaded and assign its values to the other field.
	// In Go, assigning one slice to another copy-assigns the slice descriptor (pointer, length, capacity),
	// meaning both variables will reference the exact same underlying memory buffer.
	if len(cfg.Network.Shape) > 0 {
		cfg.Network.Layers = cfg.Network.Shape
	} else if len(cfg.Network.Layers) > 0 {
		cfg.Network.Shape = cfg.Network.Layers
	}

	if cfg.Blueprint.Mode == "" {
		cfg.Blueprint.Mode = "bspline"
	}
	if cfg.Blueprint.Mode != "bspline" && cfg.Blueprint.Mode != "lut" {
		return fmt.Errorf("blueprint.mode must be 'bspline' or 'lut', got %q", cfg.Blueprint.Mode)
	}

	// Default to "identity" if no strategy is specified — this preserves backward-compatibility
	// with all existing YAML configs that predate this feature.
	if cfg.Blueprint.InitStrategy == "" {
		cfg.Blueprint.InitStrategy = "identity"
	}
	validStrategies := map[string]bool{
		"identity":       true,
		"zero":           true,
		"random_uniform": true,
		"random_normal":  true,
		"small_noise":    true,
		"greville_x2":    true,
		"greville_sin":   true,
		"greville_log":   true,
		"orthogonal":     true,
	}
	if !validStrategies[cfg.Blueprint.InitStrategy] {
		return fmt.Errorf("blueprint.init_strategy %q is not valid; choose one of: identity, zero, random_uniform, random_normal, small_noise, greville_x2, greville_sin, greville_log, orthogonal",
			cfg.Blueprint.InitStrategy)
	}

	// If orthogonal strategy is used, it applies to all edges.
	// We do not allow mixing orthogonal with per-edge overrides because orthogonalisation
	// operates on sets of sibling edges and overriding some edges breaks the orthogonality.
	if cfg.Blueprint.InitStrategy == "orthogonal" {
		for edgeID, override := range cfg.Edges {
			if override.InitStrategy != nil {
				return fmt.Errorf("blueprint.init_strategy 'orthogonal' cannot be combined with per-edge init_strategy overrides (found on edge %s)", edgeID)
			}
		}
	}

	// Validate per-edge init strategies if they are set
	for edgeID, override := range cfg.Edges {
		if override.InitStrategy != nil && !validStrategies[*override.InitStrategy] {
			return fmt.Errorf("edges.%s.init_strategy %q is not valid", edgeID, *override.InitStrategy)
		}
		if override.InitStrategy != nil && *override.InitStrategy == "orthogonal" {
			return fmt.Errorf("edges.%s.init_strategy cannot be 'orthogonal'. Orthogonal initialisation must be applied globally at the blueprint level", edgeID)
		}
	}

	if len(cfg.Network.Layers) < 2 {
		return fmt.Errorf("network.layers must have at least 2 entries (input and output), got %d", len(cfg.Network.Layers))
	}
	for i, l := range cfg.Network.Layers {
		if l < 1 {
			return fmt.Errorf("network.layers[%d] must be >= 1, got %d", i, l)
		}
	}
	if cfg.Data.YSize <= 0 {
		cfg.Data.YSize = 1
	}
	outputDim := cfg.Network.Layers[len(cfg.Network.Layers)-1]
	if cfg.Data.YSize != outputDim {
		return fmt.Errorf("data.Y_size (%d) must equal output layer size (%d)", cfg.Data.YSize, outputDim)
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
	if cfg.Splines.MinGridSize < 1 {
		cfg.Splines.MinGridSize = cfg.Splines.GridSize
	}
	if cfg.Splines.MinGridSize > cfg.Splines.GridSize {
		return fmt.Errorf("splines.min_grid_size (%d) must be <= grid_size (%d)", cfg.Splines.MinGridSize, cfg.Splines.GridSize)
	}
	if cfg.Splines.LRScaleOnExtend <= 0 || cfg.Splines.LRScaleOnExtend >= 1 {
		cfg.Splines.LRScaleOnExtend = 0.5
	}
	if cfg.Splines.ReduceThreshold <= 0 {
		cfg.Splines.ReduceThreshold = 0.20
	}
	if cfg.Splines.GridCooldown < 1 && cfg.Splines.GridCooldownLegacy > 0 {
		cfg.Splines.GridCooldown = cfg.Splines.GridCooldownLegacy
	}
	if cfg.Splines.GridCooldown < 1 {
		cfg.Splines.GridCooldown = cfg.Training.MinCycles
		if cfg.Splines.GridCooldown < 1 {
			cfg.Splines.GridCooldown = 1
		}
	}
	// Accept convergence_eps in either fractional form (0.01 = 1%) or
	// percentage form (1.0 = 1%). This avoids subtle misconfiguration while
	// keeping historical configs valid.
	//
	// Educational Comment for Beginner Go Programmers:
	// In Go, structs are passed by reference using pointers (e.g., `cfg *Config`).
	// This allows us to modify the fields of `cfg` in-place, and the changes
	// will be reflected in the caller function (such as in main.go).
	// Here, we check if the user specified the epsilon as a percentage (value >= 1.0).
	// If so, we divide it by 100.0 to convert it into its fractional equivalent
	// (for example, 1.0% becomes 0.01).
	if cfg.Training.ConvergenceEps >= 1.0 {
		cfg.Training.ConvergenceEps = cfg.Training.ConvergenceEps / 100.0
	}

	// We print the parsed value here to provide clear diagnostics at startup.
	// "%.6f" formats the floating-point number with 6 decimal places.
	// "%.2f%%" formats the percentage value with 2 decimal places followed by a literal '%' sign.
	fmt.Printf("[Config] convergence_eps: %.6f (%.2f%%)\n",
		cfg.Training.ConvergenceEps,
		cfg.Training.ConvergenceEps*100)

	// We perform a range check to ensure the resulting fractional epsilon is sensible.
	// A convergence threshold must be strictly positive (greater than 0) and not too large
	// (we limit it to 0.5, which represents a 50% relative improvement threshold).
	// Returning a non-nil error from this function is the standard Go idiom for signaling failure.
	if cfg.Training.ConvergenceEps <= 0 || cfg.Training.ConvergenceEps > 0.5 {
		return fmt.Errorf("convergence_eps %.4f is out of range (0, 0.5] after parsing",
			cfg.Training.ConvergenceEps)
	}
	if cfg.Training.LearningRate <= 0 {
		return fmt.Errorf("training.learning_rate must be > 0, got %f", cfg.Training.LearningRate)
	}
	// Educational Comment for Beginner Go Programmers:
	// In Go, struct integer fields default to 0 if not defined in the YAML file.
	// We check for zero or negative values here and fallback to a default batch size of 256.
	if cfg.Training.BatchSize <= 0 {
		cfg.Training.BatchSize = 256
	}
	if cfg.Training.BatchFlushMS <= 0 {
		cfg.Training.BatchFlushMS = 5
	}
	if cfg.Training.MaxCycles < cfg.Training.MinCycles {
		return fmt.Errorf("training.max_cycles (%d) must be >= min_cycles (%d)", cfg.Training.MaxCycles, cfg.Training.MinCycles)
	}
	switch cfg.Data.SourceTransition {
	case "T1_LoadCSVTransition", "":
		if cfg.Data.Train == "" {
			return fmt.Errorf("data.train must specify a CSV file path")
		}
	case "T1_LoadFormulaeTransition":
		if cfg.Data.TotalRows <= 0 {
			return fmt.Errorf("data.total_rows must be > 0 for T1_LoadFormulaeTransition, got %d", cfg.Data.TotalRows)
		}
		if cfg.Data.XSize <= 0 {
			return fmt.Errorf("data.X_size must be > 0 for T1_LoadFormulaeTransition, got %d", cfg.Data.XSize)
		}
		if len(cfg.Data.Formulae) == 0 {
			return fmt.Errorf("data.formulae must have at least one entry for T1_LoadFormulaeTransition")
		}
		if len(cfg.Data.Formulae) < cfg.Data.YSize {
			return fmt.Errorf("data.formulae must have at least %d entries for Y_size=%d, got %d", cfg.Data.YSize, cfg.Data.YSize, len(cfg.Data.Formulae))
		}
		// Minimum parameter counts per formula type. Slice iteration is ordered — no map iteration in hot path.
		validFormulae := map[string]int{
			"linear":    2,
			"quadratic": 3,
			"trig_sin":  3,
			"multiply":  1,
			"step":      3,
			"gaussian":  3,
			"random":    0,
			"zero":      0,
			"one":       0,
		}
		for i, f := range cfg.Data.Formulae {
			minParams, ok := validFormulae[f.Formula]
			if !ok {
				return fmt.Errorf("data.formulae[%d]: unknown formula type %q", i, f.Formula)
			}
			if len(f.Parameters) < minParams {
				return fmt.Errorf("data.formulae[%d]: formula %q requires at least %d parameters, got %d",
					i, f.Formula, minParams, len(f.Parameters))
			}
		}
	default:
		return fmt.Errorf("data.source_transition %q is not valid; choose one of: T1_LoadCSVTransition, T1_LoadFormulaeTransition",
			cfg.Data.SourceTransition)
	}
	if cfg.Output.ResultsDir == "" {
		return fmt.Errorf("output.results_dir must not be empty")
	}
	if cfg.Blueprint.Name == "" {
		return fmt.Errorf("blueprint.name must not be empty")
	}

	// Educational Comment for Beginner Go Programmers:
	// Instead of hardcoding the valid edge IDs (which only works for a 2-2-1 network),
	// we dynamically construct the set of valid edge IDs based on the network architecture shape.
	// In a KAN, for each layer `l` mapping `inDim` nodes to `outDim` nodes, the edge connecting
	// input node `i` to output node `j` has the ID string "L{l+1}_{i}{j}".
	// We store these valid IDs in a map (acting as a set for O(1) lookup efficiency).
	validEdgeIDs := make(map[string]bool)
	for l := 0; l < len(cfg.Network.Layers)-1; l++ {
		inDim := cfg.Network.Layers[l]
		outDim := cfg.Network.Layers[l+1]
		for i := 0; i < inDim; i++ {
			for j := 0; j < outDim; j++ {
				edgeID := fmt.Sprintf("L%d_%d%d", l+1, i, j)
				validEdgeIDs[edgeID] = true
			}
		}
	}

	for edgeID := range cfg.Edges {
		if !validEdgeIDs[edgeID] {
			// Educational Comment for Beginner Go Programmers:
			// If a user provides an override for an edge that does not exist in the dynamic shape,
			// we fail validation and return a clear error. We build a slice of valid edge IDs
			// to print inside the error message for better diagnostic visibility.
			var validList []string
			for k := range validEdgeIDs {
				validList = append(validList, k)
			}
			return fmt.Errorf("edges: unknown edge ID %q - valid IDs for this shape are %v", edgeID, validList)
		}
		r := ResolveEdge(cfg, edgeID)
		if r.GridSize < 1 {
			return fmt.Errorf("edges.%s: resolved grid_size must be >= 1, got %d", edgeID, r.GridSize)
		}
		if r.Order < 1 {
			return fmt.Errorf("edges.%s: resolved order must be >= 1, got %d", edgeID, r.Order)
		}
		if r.MaxGridSize < r.GridSize {
			return fmt.Errorf("edges.%s: resolved max_grid_size (%d) must be >= grid_size (%d)", edgeID, r.MaxGridSize, r.GridSize)
		}
		if r.MinGridSize > r.GridSize {
			return fmt.Errorf("edges.%s: resolved min_grid_size (%d) must be <= grid_size (%d)", edgeID, r.MinGridSize, r.GridSize)
		}
		if r.LearningRate <= 0 {
			return fmt.Errorf("edges.%s: resolved learning_rate must be > 0, got %f", edgeID, r.LearningRate)
		}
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
