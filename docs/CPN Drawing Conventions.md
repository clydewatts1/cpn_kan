# **Drawing Conventions: KAN-PCM Petri Nets**

As our architecture uses "Smart Places" (Goroutines acting as state managers) rather than traditional passive channels, our visual diagrams must reflect the Two-Phase Commit pattern and vector routing.

Use these standardized conventions when sketching or diagramming the Cosaint AI engine.

## **1\. Core Nodes (Shapes)**

* **Places (Smart State Managers):** Drawn as **Circles**.  
  * Because our Places are active Goroutines (Actors), label them with an "S" (State/Space) prefix (e.g., S1, S2).  
  * *Optional:* Draw a small database icon or a grid inside the circle to denote that it contains an internal map\[uint64\]Envelope.  
* **Transitions (Workers/Math Engines):** Drawn as **Rectangles**.  
  * Label them with a "T" prefix (e.g., T1: KAN\_Spline, T2: PCM\_Sync).  
* **Dead Letter Queue (DLQ):** Drawn as a **Double Circle** (a circle within a circle).  
  * This indicates a terminal sink where orphaned or deadlocked vectors are quarantined.

## **2\. Tokens (The Data)**

* **Tokens:** Drawn as small **Colored Dots** resting inside the Place circles.  
  * To represent our Envelope struct, write the TraceID directly next to or inside the dot (e.g., \#42).  
  * *Colors:* If you are diagramming different types of signals (e.g., a KAN vector vs. a PCM synchronization pulse), use distinct colors for the dots to represent the different data payloads.

## **3\. Arcs (The Connections)**

Because we use the Actor Model, Arcs are no longer just simple pipes. They represent specific request/response channels. Use different line styles to show exactly *how* a Transition is interacting with a Place.

* **Ingress Arc (Pushing Data):** Drawn as a **Solid Arrow** pointing *from* a Transition *to* a Place (T1 \-\> S1).  
  * *Meaning:* The Transition is blindly depositing a new mathematical vector into the Place's internal storage.  
* **Phase 1: Peek Arc:** Drawn as a **Dashed Arrow** pointing *from* a Transition *to* a Place (T1 \-\> S1 with style=dashed).  
  * *Meaning:* The Transition is asking, "Do you have TraceID \#42?" without removing the data. This represents the PeekOnly: true request.  
* **Phase 2: Consume Arc:** Drawn as a **Bold, Solid Arrow** pointing *from* a Place *to* a Transition (S1 \-\> T1 with style=bold).  
  * *Meaning:* The preconditions are met. The Transition has commanded the Place to extract the vector and delete it from its internal vault. This represents the PeekOnly: false request.

## **4\. Advanced Elements**

* **The Watchdog Supervisor:** Drawn as a **Hexagon** floating above the main network.  
  * Draw thin, dotted lines from the Watchdog to the various Places it monitors.  
  * Draw a single, solid red arrow from the Watchdog to the **DLQ**, representing the path a token takes when a deadlock is detected and the Watchdog forcefully ejects it.

## **5\. Diagramming Example: The Diamond Problem**

If you are sketching the "Shared Resource Conflict" (where S2 holds a token needed by both T1 and T2), here is how the text rules translate into Graphviz DOT code.

*Notice how T1 and T2 are both "peeking" (dashed lines) at S2, ensuring neither steals the token until they are fully ready to consume it.*

digraph CPN {  
    // Graph direction: Top to Bottom  
    rankdir=TD;  
      
    // Set default font  
    node \[fontname="Helvetica,Arial,sans-serif"\];  
    edge \[fontname="Helvetica,Arial,sans-serif", fontsize=10\];

    // \--- Define Places (Circles) \---  
    node \[shape=circle, style=solid, margin=0.1\];  
    S1 \[label="S1\\n\[ Token \#42 \]"\];  
    S2 \[label="S2 (Shared Vault)\\n\[ Token \#42 \]"\];  
    S3 \[label="S3\\n\[ Empty \]"\];

    // \--- Define Transitions (Rectangles) \---  
    node \[shape=box, style=solid, margin=0.2\];  
    T1 \[label="T1: KAN\_Spline"\];  
    T2 \[label="T2: PCM\_Sync"\];

    // \--- Define Peeking Arcs (Phase 1\) \---  
    // The Transitions ask the Places if they have the tokens.  
    edge \[style=dashed, color=black\];  
    T1 \-\> S1 \[label=" Phase 1: Peek"\];  
    T1 \-\> S2 \[label=" Phase 1: Peek"\];  
      
    T2 \-\> S2 \[label=" Phase 1: Peek"\];  
    T2 \-\> S3 \[label=" Phase 1: Peek"\];

    // \--- Define Consume Arcs (Phase 2\) \---  
    // In this scenario, T1 successfully saw \#42 in both S1 and S2, so it consumes\!  
    edge \[style=bold, color=black\];  
    S1 \-\> T1 \[label=" Phase 2: Consume"\];  
    S2 \-\> T1 \[label=" Phase 2: Consume"\];  
}  
