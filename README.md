# Getting Started with uv

This project uses **uv**, an extremely fast Python package manager and resolver.

## 1. Installation

### Windows (PowerShell):
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### macOS / Linux:
```bash
brew install curl
```
### Prerequisites

- **Python 3.11**
- **uv**: Fast Python package manager.
- **Java**: Spark requires Java 8, 11, or 17.

## 2. Project Initialization

To initialize a project like this one from scratch, the following commands are used:

- **Initialize Project**: `uv init` — Creates the basic structure and configuration files.
- **Set Python Version**: `uv python pin 3.11` — Ensures the project uses a specific version.
- **Add Dependencies**: `uv add pyspark numpy` — Installs packages and updates the lockfile.

This project uses `uv` for environment isolation and dependency management. You do not need to create a virtual environment manually.

### Step 1: Install Dependencies
```bash
uv sync
```

### Step 2: Run the Optimization Benchmark
```bash
uv run main.py
```

## 3. Understanding the uv Files

- **.python-version**: A text file that tells uv (and other tools) exactly which Python version to use for this project.
- **pyproject.toml**: The modern standard for Python project configuration. It lists your dependencies, project metadata, and build system requirements.
- **uv.lock**: A cross-platform lockfile that contains the exact versions of every dependency installed. This ensures that the code runs identically on your machine and a teammate's machine.

## 4. Overview

This project focuses on the system-level optimization of a Machine Learning algorithm—**Logistic Regression with Gradient Descent**—implemented manually on Apache Spark.

Following the principles discussed in the course webinars, this implementation demonstrates how distributed computing can be bottlenecked by communication costs and how specific Spark features can be used to mitigate these overheads to achieve maximum theoretical speedup as defined by **Amdahl's Law**.

## 5. Theoretical Basis

- **Amdahl's Law**: We optimize the parallelizable portion ($P$) of Gradient Descent (the gradient summation) while identifying the serial bottleneck (the weight update on the Driver).
- **Communication Cost**: We address the overhead of shipping weight vectors to workers through **Broadcasting**.
- **Memory vs. Compute Bound**: While individual gradient calculations are memory-bound, we optimize the overall system throughput by using **Caching** to keep data in RAM, effectively turning an I/O-heavy iterative process into a compute-centric one.

## 6. Key Optimizations Implemented

- **Data Persistence (`.cache()`)**: Prevents Spark from re-reading the dataset from the source in every iteration of Gradient Descent.
- **Broadcast Variables (`sc.broadcast()`)**: Ships the weight vector to executors once per iteration using an efficient P2P protocol, rather than sending it with every task.
- **Task Distribution (`.repartition()`)**: Aligns data partitions with the available CPU cores to eliminate data skew and ensure $100\%$ core utilization.

## 7. Project Structure

```text
spark-logistic-optimization/
├── .python-version          # Pinned to 3.11
├── pyproject.toml           # uv project configuration
├── uv.lock                  # Managed by uv
├── main.py                  # Driver script (Entry Point)
├── src/                     # Modular source code
    ├── __init__.py
    ├── utils.py             # Math helper functions (Sigmoid, Gradient)
    ├── data_loader.py       # Distributed data generation
    └── model.py             # Trainer (Naive vs. Optimized logic)
```

## 9. Results and Performance

- **Speedup**: The optimized implementation typically achieves a $10 \times$–$15 \times$ speedup over the naive version on a standard quad-core machine.
- **Correctness**: The system optimizations do not alter the mathematical outcome; Euclidean distance between Naive and Optimized weights is validated to be $< 10^{-5}$.
- **Scalability**: Performance metrics illustrate the "Plateau Effect" where communication costs and serial updates eventually limit speedup, as predicted by the Amdahl's Law formulation.
