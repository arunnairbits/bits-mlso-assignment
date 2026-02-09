# Scalable Deep Learning for Big Data
## Hybrid Parallel Architecture using Asynchronous SGD

### Assignment 2 – MLOps / Scalable Deep Learning

**Team 9**

- Vishal Gavas (2024AC05191)  
- Nair Arun Muralidhar Sreekala (2024AC05849)  
- Ankita Gopakumar Meenakshi (2024AC05600)  
- Bokka Sampath Reddy (2024AD05283)  
- Vijaya Kannegandla (2024AC05993)  

---

## 📌 Overview

This project implements a scalable deep learning framework for training large CNN models using:

- Hybrid Parallelism (Model + Data Parallelism)  
- Asynchronous SGD (Parameter Server–based)  
- Gradient Compression  
- Simulated Distributed Workers  

All experiments, results, and metrics are generated inside the Jupyter Notebook.

---

## 🚀 Installation & Usage

### Prerequisites

- Python >= 3.7  
- PyTorch >= 1.9.0  
- torchvision >= 0.10.0  
- CUDA (optional, recommended)  
- Jupyter Notebook or Google Colab  

### Setup

```bash
# Clone the repository
git clone https://github.com/arunnairbits/bits-mlso-assignment.git
cd bits-mlso-assignment

# Install dependencies
pip install torch torchvision numpy pandas matplotlib seaborn jupyter
```

---

## 📂 Project Structure

```
.
├── Group_9_MLSO_Assignment_2.ipynb
├── README.md
```

---

## 🧠 Key Components

**Parameter Server**  
Manages global model parameters and applies asynchronous updates.

**Hybrid CNN**  
Supports memory-efficient model partitioning and data-parallel execution.

**Gradient Compression**  
Reduces communication overhead by sparsifying gradients.

**Asynchronous Workers**  
Simulated workers train independently and push updates without synchronization.

---

## ▶️ How to Run

### Google Colab (Recommended)

1. Upload `Group_9_MLSO_Assignment_2.ipynb` to Google Colab  
2. Runtime → Change runtime type → GPU (T4 or better)  
3. Run all cells sequentially  

### Local Jupyter

```bash
jupyter notebook Group_9_MLSO_Assignment_2.ipynb
```

---

## ⚙️ Configuration

Key training hyperparameters such as number of workers, batch size, gradient
compression ratio, learning rate, and staleness threshold are defined and
documented inside the notebook for easy experimentation.

---

## 📊 Metrics Evaluated

- Training Time  
- Speedup  
- Throughput  
- Convergence Behavior  

---

## ✅ Conclusion

Hybrid parallelism combined with asynchronous optimization improves scalability
and efficiency for large-scale deep learning workloads, making it well-suited
for big data and distributed training scenarios.
