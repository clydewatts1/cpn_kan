# KAN-CPN Legend: Places & Transitions (Student Guide)

Welcome to the KAN-CPN network! This document explains the building blocks of our network—**Places** (where data sits) and **Transitions** (where math happens). 

Think of this architecture like a factory assembly line. The **Places** are the conveyor belts and storage bins holding materials, and the **Transitions** are the robot arms that pick up materials, change them using math, and put them on the next belt.

---

## 🟢 Forward Pass: Making Predictions

### Places
*Places that carry data forward from the inputs to the final prediction.*

* **`P1_RawDataPlace`**: The loading dock. It holds raw numbers fresh out of the dataset (like a CSV file) before any processing happens.
* **`P2_SmartPlace`**: The passport office. It takes raw data and stamps it with a unique `TraceID` (a passport) so we can track exactly which data sample is moving through the network.
* **`S3_SharedFeaturePlace`**: The splitter bins. A single data row might have multiple features ($x_0, x_1, x_2$). This place holds individual feature values ready to be sent to different parts of the network.
* **`P_H_HiddenPlace`**: The intermediate bucket. It collects the calculated activations $\phi(x)$ coming from the first layer before they get passed to the second layer.
* **`P4_AggregationPlace`**: The final collection bin. It gathers all the outputs from the last hidden layer to be summed up into the final prediction.

### Transitions
*Transitions that calculate the network's predictions.*

* **`T1_LoadCSVTransition`**: The forklift. It reads rows from the hard drive and dumps them into `P1_RawDataPlace`.
* **`T2_StamperTransition`**: The worker that stamps the passport onto the data.
* **`T3_SplitterTransition`**: The sorter. It breaks an array of features $[x_0, x_1]$ apart and routes $x_0$ to one place and $x_1$ to another.
* **`Layer1Transition` & `Layer2Transition`**: The mathematical engines of the KAN (Kolmogorov-Arnold Network). Instead of multiplying by a simple weight, these transitions apply a continuous, bendable curve called a **B-Spline** to the input $x$.
  * **Formula**: $\phi(x) = w_{base} \cdot \text{SiLU}(x) + \sum_{i} c_i B_i(x)$
  * *(SiLU is a standard activation function, and $B_i(x)$ are the B-spline curves scaled by control points $c_i$)*.
* **`T5_SumTransition`**: The accountant. It adds up everything in `P4_AggregationPlace` to produce the final prediction ($y_{pred}$), compares it to the true answer ($y_{true}$), and calculates the loss (error).
  * **Formula**: $y_{pred} = \sum_{j} \phi(h_j)$

---

## 🟠 Common / Shared Elements

*Places that bridge the gap between the forward pass and the backward pass.*

* **`S10_TestDataPlace`**: A memory bank that caches the original inputs ($x$) so they can be remembered and used later during backpropagation.
* **`P_H_VaultPlace`**: A secure locker. When a hidden layer calculates its value ($h$), it sends one copy forward to continue the prediction, and puts another copy in this vault. When we do backpropagation later, we open the vault to remember what $h$ was!
* **`P_Loss_LossPlace`**: The complaint box. It holds the final Error calculated by `T5_SumTransition`.
  * **Formula**: $\text{Error} = y_{pred} - y_{true}$
* **`P_W_SplineWeightPlace`**: The **Brain** of the edge. It runs as its own mini-server. It stores the B-spline grid, the control points ($c_i$), and the Adam Optimizer memory states. Transitions ask it for weights during the forward pass, and send it gradient updates during the backward pass.

---

## 🔵 Backward Pass: Learning from Mistakes

### Places
*Places that carry error signals backward so the network can learn.*

* **`P_Grad_GradientPlace`**: The messenger belt carrying the "blame" (gradient) backwards from layer to layer.
* **`P_GradDelta`**: A specialized waiting room. As the network calculates how much to adjust the weights for *each individual sample*, it throws those tiny adjustments into this place to wait until the whole batch is finished.

### Transitions
*Transitions that calculate how much to change the weights.*

* **`Layer2Backprop` & `Layer1Backprop`**: The detectives. They look at the error coming from the right, the original input coming from the left (from `S10` or the Vault), and figure out exactly how much to blame the B-spline weights.
  * **Weight Gradient Formula**: $\frac{\partial L}{\partial c_i} = \text{Incoming Error} \times B_i(x)$
  * They then pass the remaining blame further backward to the previous layer.
* **`TBatchUpdateTransition`**: The aggregator. It pulls all the individual gradient adjustments out of `P_GradDelta`, calculates the exact mathematical average for the batch, and sends a single `AveragedGradRequest` to the `P_W_SplineWeightPlace`.
  * **Formula**: $g_{avg} = \frac{1}{N} \sum_{k=1}^{N} g_k$

### The Adam Optimizer (Inside `P_W_SplineWeightPlace`)
When the `P_W_SplineWeightPlace` receives the averaged gradient $g_t$ from the aggregator, it updates its weights using the Adam optimizer, which acts like a ball rolling down a hill with momentum:

1. **Momentum (m)**: Remembers the direction we've been going.
   $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
2. **Velocity (v)**: Adjusts speed based on how bumpy the hill is.
   $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
3. **Bias Correction**: Fixes the math for the first few steps.
   $\hat{m}_t = \frac{m_t}{1 - \beta_1^t} \quad \text{and} \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
4. **Final Update**: Adjusts the control points ($w$).
   $w_t = w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$
