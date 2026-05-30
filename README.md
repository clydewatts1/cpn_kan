# KAN-CPN Engine
> A concurrent, token-based implementation of Kolmogorov-Arnold Networks (KAN) built on a Colored Petri Net (CPN) architecture.

> [!WARNING]
> **Prototype Status:** This project is an experimental prototype. It is actively under development to explore asynchronous, lock-free backpropagation. Features, APIs, and the engine topology are subject to change.

## Overview
The KAN-CPN engine is an advanced machine learning and AI orchestration prototype that merges Kolmogorov-Arnold Networks (KAN) with the asynchronous execution model of Colored Petri Nets (CPN). By replacing traditional matrix multiplications with learnable B-splines on network edges, and managing state strictly through typed token passing over concurrent channels, it provides a highly decoupled, concurrent training environment. It exists to prove that complex, backpropagated machine learning workflows can be implemented in a lock-free, channel-driven Actor model without relying on shared memory.

### Lookup Table (LUT) Engine Support
This engine also features a Lookup Table (LUT) execution path that replaces continuous B-spline math with discrete, fixed-point array lookups (quantization). This approach trades the smooth mathematical interpolation of B-Splines for the raw speed and simplicity of array indexing.

A key differentiator and primary intent of this LUT approach is its **direct hardware synthesizability**. By replacing computationally expensive floating-point basis functions with memory addresses, the network can be mapped directly onto Field-Programmable Gate Array (FPGA) fabric, mimicking pure digital logic circuits.

**Key LUT Features:**
* **O(1) Inference:** Feed-forward passes simply quantize the input domain into an integer index and return the value stored at that memory address.
* **Simplified Backpropagation:** Gradient updates do not require complex calculus; the error gradient is calculated and a scaled update is applied directly to the specific active bin.
* **Heterogeneous / Asymmetric Binning:** The engine supports configuring completely different bin resolutions for different edges within the same network. For example, one edge can use 512 bins for high-precision oscillatory features, while another uses just 256 bins to save memory.
* **Implicit Regularization:** As observed in empirical benchmarks, the discrete nature of LUT updates can act as a natural regularizer, sometimes preventing overfitting on highly complex or oscillatory data compared to high-order Splines.

The network architecture natively supports switching seamlessly between standard B-spline and LUT-based weights by simply modifying the YAML topology configuration.

## Motivation / Origin Story
This engine began as a hobby project born out of a fascination with Colored Petri Nets (CPN). While working on another side project that used CPNs as an AI workflow and orchestration engine, the idea emerged: *why not combine the concurrency and strict token-passing of a CPN with the mathematical architecture of Kolmogorov-Arnold Networks (KAN) and see if it works?* 

The result was an exploration into whether complex backpropagation could be executed in a lock-free, channel-driven Actor model. Later on, the Lookup Table (LUT) component was introduced as an experiment to find hardware-efficient alternatives to GPUs, leading to the current hybrid architecture.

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

## Recent Changes
* **Dynamic Network Topology:** Refactored the entire network wiring and actor Places to support dynamic network depths (e.g., `[2, 5, 10, 1]`) with variable fan-in/fan-out and generic backpropagation indexing, replacing the hardcoded `[2, 2, 1]` setup.
* **Micro-Batching Data Ingestion:** Refactored the forward data ingestion path (`T1_LoadCSVTransition`) to support time-triggered vectorized micro-batching, significantly reducing channel contention.
* **Generics Support:** Introduced `DataEnvelope[T]` and generic token-passing primitives on the forward path to improve type safety, safely parallel to the existing actor-based CPN architecture.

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
This project was developed with the assistance of advanced AI engines, primarily **Claude** and **Gemini**, leveraging a pair-programming methodology to architect the concurrency model, implement mathematical components, and generate comprehensive documentation.

## License
This project is licensed under the Apache License, Version 2.0. See the [LICENSE.md](LICENSE.md) file for the full license text.


### Running Sample Blueprints

These are a number of sample data sets in the `data` folder that can be used to test the KAN-CPN engine.

The blueprints are defined in a YAML file that specifies the network architecture and training parameters. Use the --config flag to specify the blueprint file.
```shell
go run . --config f1_additive_2_1.yaml > results/tests/f1_additive_2_1_results.txt
go run . --config f2_multiply_2_1.yaml > results/tests/f2_multiply_2_1_results.txt
go run . --config f3_quadratic_2_1.yaml > results/tests/f3_quadratic_2_1_results.txt
go run . --config f4_trig_add_2_1.yaml > results/tests/f4_trig_add_2_1_results.txt
go run . --config f5_trig_mult_2_1.yaml > results/tests/f5_trig_mult_2_1_results.txt
go run . --config f6_rational_2_1.yaml > results/tests/f6_rational_2_1_results.txt
go run . --config f7_exp_log_2_1.yaml > results/tests/f7_exp_log_2_1_results.txt
go run . --config f8_compositional_2_1.yaml > results/tests/f8_compositional_2_1_results.txt
go run . --config f9_high_freq_2_1.yaml > results/tests/f9_high_freq_2_1_results.txt
go run . --config f10_gaussian_ripple_2_1.yaml > results/tests/f10_gaussian_ripple_2_1_results.txt


go run . --config f1_additive_lut_2_1.yaml > results/tests/f1_additive_lut_2_1_results.txt
go run . --config f2_multiply_lut_2_1.yaml > results/tests/f2_multiply_lut_2_1_results.txt
go run . --config f3_quadratic_lut_2_1.yaml > results/tests/f3_quadratic_lut_2_1_results.txt
go run . --config f4_trig_add_lut_2_1.yaml > results/tests/f4_trig_add_lut_2_1_results.txt
go run . --config f5_trig_mult_lut_2_1.yaml > results/tests/f5_trig_mult_lut_2_1_results.txt
go run . --config f6_rational_lut_2_1.yaml > results/tests/f6_rational_lut_2_1_results.txt
go run . --config f7_exp_log_lut_2_1.yaml > results/tests/f7_exp_log_lut_2_1_results.txt
go run . --config f8_compositional_lut_2_1.yaml > results/tests/f8_compositional_lut_2_1_results.txt
go run . --config f9_high_freq_lut_2_1.yaml > results/tests/f9_high_freq_lut_2_1_results.txt
go run . --config f10_gaussian_ripple_lut_2_1.yaml > results/tests/f10_gaussian_ripple_lut_2_1_results.txt
```

For phased refactor work with existing repository lint debt, enforce the
"no new warnings on touched lines" gate with:

```shell
python baseline/check_lint_delta.py --base main
```

The command exits non-zero only when lint findings occur on lines changed in
this branch versus `main`.

## Empirical Results & Benchmarks

The KAN-CPN engine was evaluated across 10 mathematical benchmark functions (f1 to f10) to compare the continuous **B-Spline** representation against the discrete **Lookup Table (LUT)** quantized model (`bins=256`).

Below is the summary of the final training and testing Mean Squared Errors (MSE):

| Benchmark ID | Function / Target Relation | Model Type | Final Train MSE | Final Test MSE |
| :--- | :--- | :--- | :--- | :--- |
| **f1** | Additive: $y = x_1 + x_2$ | B-Spline | 0.007642 | 0.019579 |
| | | LUT | 1.030558 | 1.028070 |
| **f2** | Multiply: $y = x_1 \cdot x_2$ | B-Spline | 0.011845 | 0.019528 |
| | | LUT | 0.092763 | 0.097125 |
| **f3** | Quadratic: $y = x_1^2 + x_2^2$ | B-Spline | 0.003265 | 0.009765 |
| | | LUT | 0.109856 | 0.105219 |
| **f4** | Trig Add: $y = \sin(\pi x_1) + \cos(\pi x_2)$ | B-Spline | 0.064893 | 0.083286 |
| | | LUT | 0.070019 | 0.060702 |
| **f5** | Trig Mult: $y = \sin(\pi x_1) \cdot \cos(\pi x_2)$ | B-Spline | 0.057726 | 0.070248 |
| | | LUT | 0.066314 | 0.057787 |
| **f6** | Rational: $y = \frac{x_1}{1 + x_2^2}$ | B-Spline | 0.027342 | 0.052633 |
| | | LUT | 0.101685 | 0.099206 |
| **f7** | Exp Log: $y = e^{x_1} \cdot \ln(x_2 + 1)$ | B-Spline | 0.016821 | 0.023335 |
| | | LUT | 0.069044 | 0.074285 |
| **f8** | Compositional: $y = \sin(\pi(x_1 + x_2))$ | B-Spline | 0.029035 | 0.054196 |
| | | LUT | 0.088723 | 0.107576 |
| **f9** | High Freq: $y = \sin(3\pi x_1) + \cos(3\pi x_2)$ | B-Spline | 0.073141 | 0.103048 |
| | | LUT | 0.078706 | 0.074038 |
| **f10** | Gaussian Ripple: $y = \sin(\pi \sqrt{x_1^2 + x_2^2})$ | B-Spline | 0.057152 | 0.071656 |
| | | LUT | 0.059047 | 0.052146 |

Note that these tests were done with the default settings for the KAN-CPN engine. For example, the number of training iterations, the learning rate, the batch size, etc. These settings can be changed to tune the performance of the engine.

### Empirical Insights & Comparison

1. **Spline Representation Power:** B-Splines achieved significantly lower final Train and Test MSE across most smooth mathematical relations (e.g., $f1$, $f2$, $f3$, $f6$). The cubic polynomial basis functions provide a continuous representation space that can resolve smooth curvature with high precision.
2. **LUT Quantization Regularization:** Although LUT-based networks have coarser gradients and step updates, they demonstrated competitive or superior generalisation on oscillatory functions. For example, on the **f10 (Gaussian Ripple)** benchmark, the LUT version outperformed the B-Spline model on the unseen test set (`0.052146` vs `0.071656` Test MSE), acting as an implicit regularizer that prevents overfitting to local spline grids.
3. **Quantization Resolution Limits:** For simple additive functions like $f1$, standard backpropagation updates B-Splines to a near-perfect fit. However, the LUT network hits a performance floor (`MSE ≈ 1.03`), illustrating the resolution limitations of discrete quantization bins (`bins=256`) when mapping extremely uniform, low-complexity regions without interpolation smoothing.


## References

1. Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., & Tegmark, M. (2024). *KAN: Kolmogorov-Arnold Networks*. arXiv preprint arXiv:2404.19756.
2. Jensen, K. (1997). *Coloured Petri Nets: Basic Concepts, Analysis Methods and Practical Use*. Springer-Verlag.
3. Hewitt, C., Bishop, P., & Steiger, R. (1973). *A Universal Modular ACTOR Formalism for Artificial Intelligence*. IJCAI.
4. Wang, E., Davis, J. J., Cheung, P. Y. K., & Constantinides, G. A. (2019). *LUTNet: Rethinking Inference in FPGA Soft Logic*. IEEE 27th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM).
5. Umuroglu, Y., et al. (2020). *LogicNets: Co-Designed Neural Networks and Circuits for Extreme-Throughput Applications*. Field-Programmable Logic and Applications (FPL).
6. Andrawes, A., et al. (2024). *NeuraLUT: Hiding Neural Network Density in Boolean Synthesizable Functions*. arXiv preprint arXiv:2402.13886.