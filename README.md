# Accelerated Gradient Optimization for Sparse ML Models (AC-FGM vs Sklearn)

This project implements the **Auto-Conditioned Fast Gradient Method (AC-FGM)** and evaluates its performance on regression and classification problems.  
The goal is to study how an **accelerated first-order optimization algorithm** behaves compared with standard machine learning solvers such as **Scikit-learn's Lasso and Logistic Regression**.

---

# Intuition

Most machine learning models are trained using **gradient-based optimization**.  
However, classical gradient descent can be slow when optimizing high-dimensional problems with regularization.

The **Fast Gradient Method (FGM)** accelerates convergence using momentum and adaptive step updates, theoretically achieving a convergence rate of:

O(1/k²)

instead of the standard O(1/k).

The **Auto-Conditioned FGM (AC-FGM)** extends this idea by automatically estimating the smoothness of the objective function, avoiding expensive line-search procedures.

In practice, this project investigates whether such theoretical acceleration translates into better performance for real machine learning tasks

---

# Project Structure
```bash
ac-fgm-optimization/
│
├── 2310.10082v3_main_paper.pdf # The original research paper describing the AC-FGM.  
├── AC_FGM_MNIST.ipynb          # Main implementation notebook
├── Overview.pdf                # A short report summarizing the project
└── README.md
```

## Requirements

This project depends on several Python libraries for numerical computation, machine learning, and visualization.

### Install dependencies

```bash
pip install -r requirements.txt
```

### Python version

Recommended Python version:

```
Python >= 3.10
```

--

# Experiments

Two main experiments were conducted:

1. **Synthetic Sparse Regression**
2. **Binary Classification on MNIST (digits 0 vs 8)**

The AC-FGM implementation was compared with optimized implementations from **Scikit-learn**.

---

# Dataset 1: Synthetic Sparse Regression

Generated dataset:

- Training samples: **1000**
- Test samples: **200**
- Features: **50**
- True sparsity: **10 / 50 (20%)**

Results summary:

| Method | RMSE Train | RMSE Test | Sparsity | Runtime |
|------|------|------|------|------|
| AC-FGM | 0.126 | 0.215 | 66% | 0.44s |
| Sklearn Lasso | 0.126 | 0.215 | 18% | 0.005s |

Observations:

- Both methods reach **the same objective value and prediction error**.
- Scikit-learn is **much faster** due to optimized solvers.
- AC-FGM produces **less sparse solutions**, suggesting the proximal step could be improved.

---

# Dataset 2: MNIST (Digits 0 vs 8)

The MNIST dataset was filtered to create a balanced binary classification task.

Dataset:

- Total samples: **6000**
- Features: **784 pixels**
- Class distribution: **3000 zeros / 3000 eights**

Train/test split:

- Train: **5400**
- Test: **600**

---

# MNIST Results

Across different regularization strengths (λ):

| Lambda | Method | Test Accuracy | Runtime |
|------|------|------|------|
| 0.001 | AC-FGM | 0.9917 | 13.8s |
| 0.001 | Sklearn Logistic L1 | 0.9933 | 0.19s |
| 0.010 | AC-FGM | 0.9850 | 14.1s |
| 0.010 | Sklearn Logistic L1 | 0.9833 | 0.16s |
| 0.100 | AC-FGM | 0.9733 | 15.2s |
| 0.100 | Sklearn Logistic L1 | 0.9700 | 0.14s |

Key observations:

- Accuracy is comparable between AC-FGM and Scikit-learn.
- AC-FGM achieves stable performance across different regularization levels.
- However, runtime is significantly slower due to fixed oracle calls and lack of optimized solvers.

---

# Effect of Training Size

Training size was varied from 200 to 800 samples.

Both methods improve with more data, following a typical learning curve.

Observations:

- AC-FGM performs slightly better with very small datasets.
- Scikit-learn scales better as data size increases.
- AC-FGM appears less sensitive to dataset size, but less efficient computationally.

Example learning curve:

![Learning Curve](learning_curve.png)

---

# Key Takeaways

- AC-FGM successfully reproduces the theoretical behavior of accelerated gradient methods.
- The implementation achieves competitive classification accuracy (~97–99%).
- However, optimized solvers in Scikit-learn remain much faster and more efficient in practice.
- AC-FGM may still be valuable for research scenarios or custom regularization problems where standard solvers are unavailable.

---

# Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Scipy

---

# Summary

This project explores the gap between optimization theory and practical machine learning performance.

While accelerated gradient methods provide strong theoretical guarantees, optimized libraries such as Scikit-learn still dominate in terms of speed, sparsity, and practical usability.

---

# Authors
- **Vuong Khang Huynh** - Ho Chi Minh City University of Technology - VNU-HCM
- **Huu Loi Bui** - Ho Chi Minh City University of Technology - VNU-HCM"# ac-fgm-for-sparse-model" 
