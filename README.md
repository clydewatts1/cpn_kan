# KAN-CPN Engine
> A concurrent, token-based implementation of Kolmogorov-Arnold Networks (KAN) built on a Colored Petri Net (CPN) architecture.

## Overview
The KAN-CPN engine is an advanced machine learning and AI orchestration prototype that merges Kolmogorov-Arnold Networks (KAN) with the asynchronous execution model of Colored Petri Nets (CPN). By replacing traditional matrix multiplications with learnable B-splines on network edges, and managing state strictly through typed token passing over concurrent channels, it provides a highly decoupled, concurrent training environment. It exists to prove that complex, backpropagated machine learning workflows can be implemented in a lock-free, channel-driven Actor model without relying on shared memory.

### Lookup Table (LUT) Engine Support
This engine also features a Lookup Table (LUT) execution path that replaces continuous B-spline math with discrete, fixed-point array lookups (quantization). This enables faster inference and updates, mapping well to edge devices and parallel hardware. The network architecture natively supports switching between standard B-spline and LUT-based weights through configuration.

## Architecture / Design Notes
The engine treats the neural network as a two-stroke Petri Net (Feed Forward and Backpropagation). 

* **Nodes are Goroutines:** 
  * **Places (State Managers):** Manage internal memory (e.g., Spline Weights) and synchronize tokens by `TraceID`.
  * **Transitions (Stateless Workers):** Execute raw math, routing, and data processing.
* **Edges are Channels (Arcs):** Native Go channels provide natural backpressure and strict typing.
* **Fat Tokens:** Data travels in "Envelopes" containing the mathematical value AND a unique `TraceID`. The original input data is carried to the end of the Feed Forward layer, allowing Stateless Backpropagation without complex memory lookups.

```mermaid
graph TD
    subgraph Layer A: Feed Forward
        R[Raw Data] --> P1[P1_RawDataPlace]
        P1 --> T1[T1_LoadCSVTransition]
        T1 --> P2[P2_SmartPlace]
        P2 --> T3[T3_SplitterTransition]
        T3 --> S3[Shared Feature Places]
        S3 --> T4[Forward Edge Transitions]
        T4 --> PH[Hidden Places]
        PH --> T5[T5_SumTransition]
        T5 --> P4[Aggregation Place]
    end

    subgraph Layer B: Backward Propagation
        P4 --> PL[Loss Place]
        PL --> T7[Backprop Edge Transitions]
        T7 --> PG[Gradient Place]
        PG --> PW[Spline Weight Place Update]
    end
```

## Installation & Setup
**Requirement:** Go 1.21 or higher.

1. Clone the repository and navigate to the project root.
2. Download dependencies:
   ```bash
   go mod tidy
   ```
3. Run the engine directly or compile it into an executable:
   ```bash
   # Build the executable
   go build -o cpn_kan.exe .
   
   # Or run directly
   go run .
   ```

## Configuration / Environment Variables
The project relies on a YAML configuration file rather than environment variables. 

| Key | Default | Description | Required? |
| :--- | :--- | :--- | :--- |
| `blueprint.name` | `""` | Short identifier used as default output file prefix. | **Yes** |
| `network.layers` | `[2, 2, 1]` | Node counts at each layer (e.g., 2 inputs -> 2 hidden -> 1 output). | **Yes** |
| `splines.grid_size` | `5` | Number of equal intervals the [0,1] domain is divided into. | **Yes** |
| `splines.order` | `3` | Polynomial degree of each piece (3 = cubic). | **Yes** |
| `splines.max_grid_size` | `20` | Hard upper limit for dynamic grid extension. | Optional |
| `training.learning_rate` | `0.0003` | Gradient descent step size. | **Yes** |
| `training.max_cycles` | `600` | Hard cap on training cycles. | Optional |
| `training.convergence_eps` | `0.01` | Stop when per-cycle MSE improvement drops below this fraction. | Optional |
| `data.train` | `data_two_train.csv`| Path to the training CSV file. | **Yes** |
| `output.results_dir` | `results` | Directory for exporting metrics and weights. | **Yes** |

**Example `network_config.yaml` snippet:**
```yaml
blueprint:
  name: kan_221_compositional
  version: "1.0"
network:
  layers: [2, 2, 1]
splines:
  grid_size: 5
  order: 3
  max_grid_size: 20
training:
  learning_rate: 0.0003
  max_cycles: 600
  convergence_eps: 0.01
data:
  train: data_two_train.csv
output:
  results_dir: results
```

## Usage Examples

**1. Basic Run with Default Config:**
By default, the engine looks for `network_config.yaml` and `data.csv` in the current directory.
```bash
go run .
```

**2. Running with Custom Configuration and Data:**
You can override the config file and the dataset using CLI flags.
```bash
go run . --config f8_compositional_2_1.yaml --data data_two_train.csv --test data_two_test.csv
```

**3. Running via Compiled Executable:**
```bash
./cpn_kan.exe --config network_config.yaml -d data_single.csv
```

## Running Tests
The KAN-CPN engine includes a comprehensive, standard-library-only test suite covering both mathematical core logic and asynchronous Colored Petri Net execution.

### Test Categories
1. **B-Spline Mathematical Logic Unit Tests** ([spline_math_test.go](file:///c:/KANCPN/cpn_kan/spline_math_test.go)):
   - Cox-de Boor recursion base cases (order $k=1$) and recursive cases (order $k=3$) within [basisFunction](file:///c:/KANCPN/cpn_kan/spline_math.go#L51).
   - Validation of the partition of unity property (sum of basis functions equals $1.0$).
   - B-Spline curve evaluation via [EvaluateSpline](file:///c:/KANCPN/cpn_kan/spline_math.go#L36).
   - Vector dimensionality, grid spacing, knot monotonicity, and Greville Abscissae approximations during B-Spline weight initialization with [NewSplineWeights](file:///c:/KANCPN/cpn_kan/spline_math.go#L12).
   - Identity-initialization checks on the domains $[0, 1]$ and $[-1, 1]$.

2. **Concurrency & CPN Actor Message-Passing Tests** ([core_structures_test.go](file:///c:/KANCPN/cpn_kan/core_structures_test.go)):
   - **Two-Phase Commit Protocol:** Checks that peeking on a [TokenRequest](file:///c:/KANCPN/cpn_kan/core_structures.go#L54) does not consume the token, while non-peeking requests correctly remove it from the Place's vault.
   - **Concurrency and Deadlock Checks:** Validates multi-goroutine concurrent reads on [WeightReadRequest](file:///c:/KANCPN/cpn_kan/core_structures.go#L91) and asynchronous writes on [WeightUpdateRequest](file:///c:/KANCPN/cpn_kan/core_structures.go#L98).
   - **Transition Math Integration:** Verifies that transition T5 (`T5_SumTransition.go`) correctly accumulates outputs, computes predictions, forwards error gradients downstream, and terminates gracefully upon receiving `nil` tokens.

### How to Run Tests
To run all tests in the workspace with verbose output and fresh execution state (disabling caching):
```bash
go test -v -count=1 .
```

> [!IMPORTANT]
> The Go race detector (`-race` flag) is excluded from the default test command. Because the race detector requires CGO, running with `-race` will fail in environments where `gcc` is not configured on the system `PATH` (such as standard Windows development environments).

> [!NOTE]
> Under identity-initialization ([NewSplineWeights](file:///c:/KANCPN/cpn_kan/spline_math.go#L12)), the generated B-spline uses an open, non-clamped uniform knot vector. Consequently, the initialized spline evaluates to $\phi(x) = x + \text{offset}/2$, where $\text{offset} = 1 / \text{gridSize}$. For example, with `gridSize = 5` (offset = $0.2$) on the domain $[0, 1]$, the function evaluates to $x + 0.1$. This is a mathematically correct and verified property of open knot vectors under identity spline construction.

## Project Structure
```text
cpn_kan/
├── main.go                     # Entry point, initializes Goroutines, channels, and training loop
├── config.go                   # YAML configuration parser and validation
├── core_structures.go          # Token definitions (Envelopes, RawData, TraceID)
├── core_structures_test.go     # Concurrency & message-passing integration tests
├── spline_math.go              # Mathematical core for B-Spline computation
├── spline_math_test.go         # Table-driven unit tests for B-spline calculations
├── P_*.go                      # CPN Places (State Managers: Vault, SplineWeight, Gradient)
├── S_*.go                      # CPN Smart Places (Shared Feature, Test Data)
├── T_*.go                      # CPN Transitions (Stateless Workers: Splitter, Sum, Stamper)
├── data/                       # Directory containing CSV training/testing datasets
├── docs/                       # Technical documentation and architecture diagrams
└── network_config.yaml         # Default configuration file
```

## Contributing / Development Notes
* **Concurrency over Locks:** Avoid shared memory. Agents and nodes must communicate exclusively by passing tokens through Go channels.
* **Educational Commenting (CRITICAL RULE):** You MUST add detailed, step-by-step comments to all generated or modified code. Explain *what* the code does and *why* specific Go features (like channels, struct tags, or pointers) are used.
* **Error Handling:** Route errors to a dedicated error channel or log them explicitly. Never silently swallow errors.
* **Naming Conventions:** Use `camelCase` for variables/functions and `PascalCase` for structs/interfaces. Use CPN terminology for components (e.g., `Place`, `Transition`, `Token`).

## Development Environment & AI Engines
This project was developed with the assistance of advanced AI engines, primarily **Claude** and **Gemini**, leveraging a pair-programming methodology to architect the concurrency model, implement mathematical components, and generate comprehensive documentation. The development process utilizes the Cosaint AI orchestration principles for agentic workflow management.

## References
* **Kolmogorov-Arnold Networks (KAN):** Inspired by the Kolmogorov-Arnold representation theorem, replacing fixed activation functions with learnable functions on the edges.
* **Colored Petri Nets (CPN):** Utilized for asynchronous, token-based state management, enabling lock-free concurrent execution.
* **Lookup Tables (LUT) & Quantization:** Applying fixed-point arithmetic and discrete binning for efficient hardware-level neural network inference.

## License
This project is licensed under the Apache License, Version 2.0. See the [LICENSE.md](LICENSE.md) file for the full license text.


### Running Sample Blueprints

These are a number of sample data sets in the `data` folder that can be used to test the KAN-CPN engine.

The blueprints are defined in a YAML file that specifies the network architecture and training parameters.  Use the --config flag to specify the blueprint file.  use the -d flag to specify the data file.
```shell
go run . --config f1_additive_2_1.yaml
go run . --config f2_multiply_2_1.yaml
go run . --config f3_quadratic_add_2_1.yaml
go run . --config f4_trig_add_2_1.yaml
go run . --config f5_trig_mult_2_1.yaml
go run . --config f6_rational_2_1.yaml
go run . --config f7_exp_log_2_1.yaml
go run . --config f8_composite_2_1.yaml
go run . --config f9_high_freq_2_1.yaml
go run . --config f10_gaussian_ripple_2_1.yaml


go run . --config f1_additive_lut_2_1.yaml
go run . --config f2_multiply_lut_2_1.yaml
go run . --config f3_quadratic_add_lut_2_1.yaml
go run . --config f4_trig_add_lut_2_1.yaml
go run . --config f5_trig_mult_lut_2_1.yaml
go run . --config f6_rational_lut_2_1.yaml
go run . --config f7_exp_log_lut_2_1.yaml
go run . --config f8_composite_lut_2_1.yaml
go run . --config f9_high_freq_lut_2_1.yaml
go run . --config f10_gaussian_ripple_lut_2_1.yaml

```