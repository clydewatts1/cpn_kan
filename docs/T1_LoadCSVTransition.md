# **T1_LoadCSVTransition.md**

## **Classification**
* **Type:** Transition (Source Transition)

---

## **Summary for the Layman**
Think of `T1_LoadCSVTransition` as a **factory hopper** that ingests raw materials (data). 

Its job is to open a CSV spreadsheet file on your computer, read it line by line (so it doesn't overload the computer's memory, even if the file contains millions of rows), convert the text entries into mathematical decimal numbers, separate the input features from the target answers (the final column), package them up, and push them into the network's first waiting room (`P1_RawDataPlace`).

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_1$):** Acts as the **source transition** of the Petri Net.
* **Arcs:**
  - It has zero input arcs (it does not read from any place in the Petri Net).
  - It has a single output arc pointing to $S_1$ (`outPlace chan<- RawData`).
* **Ingestion Logic:**
  - Reads data samples from a CSV file.
  - Dynamically routes columns: columns $0$ to $N-1$ are treated as input vector $X$, and the last column $N$ is treated as the target $Y$.
  - Emits `RawData` tokens onto the output channel.

---

## **Explanation of the Go Code**
The file defines the function `T1_LoadCSVTransition`:

1. **File Management:**
   - `os.Open(filename)`: Opens the file.
   - `defer file.Close()`: Ensures the file is safely closed when the function exits.
2. **Streaming CSV Reader (`csv.NewReader`):**
   - The reader processes rows in a loop: `record, err := reader.Read()`.
   - Checks for `io.EOF` (End of File) to break the loop.
3. **Parsing & Routing:**
   - Converts strings to float64 using `strconv.ParseFloat`.
   - Places the last element of the record into `yVector` and the preceding elements into `xVector`.
4. **Token Delivery:**
   - Assembles `RawData` and pushes it onto `outPlace <- rawToken`.
   - Closes the channel (or returns) to signal completion.
