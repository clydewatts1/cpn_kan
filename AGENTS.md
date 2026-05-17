# **Cosaint AI \- Agent Context & Guidelines**

## **Project Overview**

Cosaint AI is an advanced AI orchestration platform built around a Colored Petri Net (CPN) architecture. The engine manages complex, asynchronous agentic workflows by passing strongly-typed tokens through a network of defined states and transitions.

## **Tech Stack**

* **Primary Language:** Go (1.21+)  
* **Concurrency:** Native Go channels and goroutines  
* **Integration:** Model Context Protocol (MCP) for tool and server connectivity

## **Architectural Rules**

### **1\. The CPN Engine**

* **Tokens:** All data moving through the network must be encapsulated as a "Token" with a defined color/type.  
* **Transitions:** State changes and agent triggers must occur strictly within defined transitions. Do not bypass the CPN flow to execute ad-hoc functions.  
* **Firing Modes:** Agents operate under specific fireMode configurations (e.g., synchronous, asynchronous). Respect the assigned mode when implementing agent execution logic.

### **2\. Concurrency & State**

* Avoid shared memory. Agents must communicate exclusively by passing tokens through Go channels.  
* Always handle context.Context for timeouts, cancellations, and graceful shutdowns across all goroutines.  
* Never leave an empty catch or silently swallow errors; route errors to a dedicated error channel or log them explicitly.

## **Coding Conventions & Style**

* **Educational Commenting (CRITICAL RULE):** The human developer reading this code is a beginner Go programmer. You MUST add detailed, step-by-step comments to all generated code. Explain *what* the code does and *why* you are using specific Go features (e.g., explain how a channel works when you use one, why you are passing a pointer, or how a context prevents memory leaks).  
* **Naming:** Use camelCase for variables/functions and PascalCase for structs/interfaces. Explain your naming choices if they relate to CPN concepts.  
* **Error Handling:** Use defensive programming. Return error as the last return value for any function that can fail, and comment on why the error might occur.  
* **Testing:** Co-locate test files with the source (e.g., engine\_test.go next to engine.go).

## **Operational Boundaries (Strict Constraints)**

* **Do Not Modify:** Files located in the /vendor or .github/ directories unless explicitly instructed.  
* **No Hardcoded Credentials:** Never hardcode API keys or secrets; always use environment variables or a configuration manager.  
* **Generic AI Terminology:** In documentation and comments, use generic terms like "Generative AI" or "LLM" rather than specifying distinct model brand names.

## **MCP Server Integration**

* When building or modifying MCP servers, adhere strictly to the standard protocol specifications.  
* Ensure all tool definitions and resource schemas are cleanly separated from the core routing logic.