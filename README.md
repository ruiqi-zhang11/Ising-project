# Phase Transition Recognition of 2D Ising Model via CNN

Welcome to the repository for the **2D Ising Model Phase Transition Recognition** project. This project explores the intersection of statistical physics and deep learning by utilizing a Convolutional Neural Network (CNN) to automatically identify phase transitions and extract order-parameter-like features from raw spin configurations, without prior physical labels regarding the order parameter.

## Executive Summary
The two-dimensional Ising model is a paradigmatic system in statistical physics, exhibiting a continuous order-disorder phase transition near the critical temperature $T_c = 2\ln(1+\sqrt{2}) J/k_B \approx 2.269 J/k_B$. Traditionally, recognizing this transition relies on explicit calculations of thermodynamic observables (e.g., magnetization). 

This project demonstrates a **"Science for AI / AI for Science"** approach:
* **Physical Data Generation:** Utilized the Metropolis Monte Carlo algorithm to simulate a $32 \times 32$ 2D Ising spin lattice, generating 8,000 thermal equilibrium spin configurations across diverse temperature regimes.
* **Deep Learning Architecture:** Architected and trained a custom 3-layer CNN from scratch using PyTorch to classify the system into ordered (ferromagnetic) and disordered (paramagnetic) phases.
* **Unsupervised Feature Extraction & Physics Insight:** The trained CNN achieved **100% classification accuracy** on the test set. More importantly, when extrapolating the model to the unseen critical region, the network's output probability curve spontaneously exhibited a sharp S-shaped transition. The predicted critical temperature $T_c \approx 2.27 J/k_B$ deviates by only **0.04%** from Onsager's exact analytical solution, proving the network's capacity to autonomously learn physical order parameters.

---

## Repository Structure

The codebase is modularized into data generation, model training, and visualization:

* **`ising_mc.py`**: The Metropolis Monte Carlo physics simulation script. Handles the random spin flips, thermalization (warm-up), and periodic sampling to build the dataset.
* **`ising_cnn.py`**: The PyTorch pipeline. Contains the custom `IsingDataset` class, the 3-layer `IsingCNN` model architecture, and the complete training/validation loop with cross-entropy loss and learning rate scheduling.
* **`ising_visualize.py`**: Model evaluation and visualization script. Loads the trained weights to perform inference on dense temperature points covering the critical region, generating spin configuration plots, confusion matrices, and the critical probability curve.
* **`data/`**: Directory containing the generated raw `.npy` arrays (spin configurations, labels, and temperatures).
* **`results/`**: Directory storing the trained model weights (`cnn_model.pth`), loss logs, and output figures.

---

## Dependencies

This project is built with Python and relies on standard machine learning and scientific computing libraries. 

Main dependencies include:
* `torch` (PyTorch)
* `numpy`
* `matplotlib`
* `seaborn`
* `scikit-learn`

---

## Key Results

1.  **Fast Convergence:** The CNN captures the distinct spatial features of the ferromagnetic domains and random paramagnetic states, converging to near-zero loss and 100% validation accuracy within the very first epoch.
2.  **Locating Critical Temperature:** By analyzing the probability of the ordered phase **P(ordered)** versus Temperature **T**, the CNN accurately localizes the phase transition. The sharp drop in probability mirrors the physical magnetization curve, showcasing deep learning's potential in discovering physical laws from raw structural data.