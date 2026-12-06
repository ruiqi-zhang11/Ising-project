# Phase Transition Identification in the 2D Ising Model with a CNN

This repository contains the code and report for a course project on identifying the order–disorder phase transition of the two-dimensional (2D) Ising model using a convolutional neural network (CNN).

The 2D Ising model undergoes a continuous transition from a ferromagnetic (ordered) phase to a paramagnetic (disordered) phase at the Onsager critical temperature:

$$T_c = \frac{2J}{k_B \ln(1 + \sqrt{2})} \approx 2.269\, J/k_B$$

Instead of computing the magnetization directly, I generate equilibrium spin configurations on a $32 \times 32$ square lattice using the Metropolis Monte Carlo algorithm and train a 3-layer CNN on temperatures away from the transition ($T \in [1.0, 2.0]\, J/k_B$ and $T \in [2.5, 4.0]\, J/k_B$). When evaluated across the unseen critical region, the network's predicted probability of the ordered phase, $P(\text{ordered})$, drops sharply around $T_c^{\text{CNN}} \approx 2.27\, J/k_B$, within 0.04% of Onsager's exact value.

Full report: [`2D_Ising_Phase_Transition_CNN.pdf`](./2D_Ising_Phase_Transition_CNN.pdf)

## Repository Structure

- `2D_Ising_Phase_Transition_CNN.pdf`: Project report with methodology, results, and code appendices.
- `Appendix/ising_mc.py`: Metropolis Monte Carlo simulation on a $32 \times 32$ lattice with periodic boundary conditions. Generates 8,000 equilibrated spin configurations (500 per temperature across 16 temperatures) and saves them to `Appendix/data/`.
- `Appendix/ising_cnn.py`: PyTorch dataset wrapper, 3-layer CNN (`IsingCNN`), and training/validation loop (80/20 split, Adam optimizer, cross-entropy loss, 20 epochs). Saves model weights and training logs to `Appendix/results/`.
- `Appendix/ising_visualize.py`: Loads the trained model, evaluates it on 30 evenly spaced temperatures across $T \in [1.0, 4.0]$ $J/k_B$ (200 configurations per temperature), and generates all figures in `Appendix/results/`.
- `Appendix/data/`: Generated `.npy` arrays (`configs.npy`, `labels.npy`, `temps.npy`).
- `Appendix/results/`: Saved weights (`cnn_model.pth`), loss/accuracy logs, and output plots.

## Requirements

- Python 3.8+
- `torch`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Install dependencies with:

```bash
pip install torch numpy matplotlib seaborn scikit-learn
```

## Usage

Run the three scripts from inside the `Appendix/` directory:

```bash
cd Appendix

# 1. Generate equilibrium spin configurations (8,000 samples)
python ising_mc.py

# 2. Train the 3-layer CNN classifier
python ising_cnn.py

# 3. Sweep across the critical region and generate plots
python ising_visualize.py
```

## Summary of Results

- **Classification accuracy:** The CNN reaches 100% validation accuracy within the first epoch (and zero errors across all 8,000 dataset samples), as the training and validation temperatures lie well outside the critical window.
- **Critical temperature estimate:** Across the unseen critical region ($2.0 < T < 2.5$ $J/k_B$), $P(\text{ordered})$ follows a sharp sigmoid drop from $1.000$ ($T < 2.1$ $J/k_B$) to $0.000$ ($T > 2.4$ $J/k_B$). Taking the midpoint $P(\text{ordered}) = 0.5$ yields $T_c^{\text{CNN}} \approx 2.27$ $J/k_B$, numerically close to Onsager's exact value ($2.269$ $J/k_B$).

<img src="Appendix/results/fig3_acc_vs_T.png" alt="CNN Output vs Temperature" width="650">

*Note: In `Appendix/results/`, `fig3_acc_vs_T.png` and `fig4_confusion_matrix.png` correspond to Figure 4 and Figure 3 in the report, respectively.*
