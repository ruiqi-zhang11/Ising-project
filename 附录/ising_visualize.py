import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os

# ─────────────────────────────────────────
# 加载模型
# ─────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class IsingCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*4*4, 128), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = IsingCNN().to(device)
model.load_state_dict(torch.load("results/cnn_model.pth", map_location=device))
model.eval()

# ─────────────────────────────────────────
# 重新生成覆盖临界区的温度序列（用于测试）
# ─────────────────────────────────────────
def metropolis_sweep(spin, T, J=1.0):
    L = spin.shape[0]
    for _ in range(L * L):
        i, j = np.random.randint(L), np.random.randint(L)
        neighbors = (spin[(i+1)%L,j] + spin[(i-1)%L,j] +
                     spin[i,(j+1)%L] + spin[i,(j-1)%L])
        dE = 2 * J * spin[i,j] * neighbors
        if dE < 0 or np.random.rand() < np.exp(-dE/T):
            spin[i,j] *= -1
    return spin

def generate_configs_at_T(T, N=200, L=32, N_warmup=5000, N_sweep=200):
    spin = np.random.choice([-1,1], size=(L,L))
    for _ in range(N_warmup):
        spin = metropolis_sweep(spin, T)
    configs = []
    for _ in range(N):
        for _ in range(N_sweep):
            spin = metropolis_sweep(spin, T)
        configs.append(spin.copy())
    return np.array(configs, dtype=np.float32)

# 密集温度点（覆盖临界区）
T_test = np.linspace(1.0, 4.0, 30)
Tc = 2.269

print("生成测试数据（覆盖临界区）...")
acc_list, prob_list = [], []

for T in T_test:
    configs = generate_configs_at_T(T, N=200)
    X = torch.tensor(configs).unsqueeze(1).to(device)
    with torch.no_grad():
        logits = model(X)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(1).cpu().numpy()
    # label: 0=有序, 1=无序
    true_label = 0 if T < Tc else 1
    acc  = (preds == true_label).mean()
    prob_ordered = probs[:,0].mean().item()   # 属于有序相的平均概率
    acc_list.append(acc)
    prob_list.append(prob_ordered)
    print(f"T={T:.2f} | Acc={acc:.3f} | P(ordered)={prob_ordered:.3f}")

os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────
# 图1：自旋构型可视化
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
T_show = [1.0, 1.5, 2.0, 2.2, 2.4, 2.8, 3.5, 4.0]
for ax, T in zip(axes.flat, T_show):
    configs = generate_configs_at_T(T, N=1, N_warmup=5000, N_sweep=500)
    ax.imshow(configs[0], cmap="RdBu", vmin=-1, vmax=1)
    color = "blue" if T < Tc else "red"
    phase = "Ordered" if T < Tc else "Disordered"
    ax.set_title(f"T={T:.1f} ({phase})", color=color, fontsize=10)
    ax.axis("off")
fig.suptitle("Ising Model Spin Configurations at Different Temperatures", fontsize=13)
plt.tight_layout()
plt.savefig("results/fig1_spin_configs.png", dpi=150, bbox_inches="tight")
plt.show()
print("图1已保存")

# ─────────────────────────────────────────
# 图2：训练曲线（重新绘制更美观版本）
# ─────────────────────────────────────────
train_losses = np.load("results/train_losses.npy")
val_losses   = np.load("results/val_losses.npy")
val_accs     = np.load("results/val_accs.npy")
epochs = np.arange(1, len(train_losses)+1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(epochs, train_losses, label="Train Loss", color="steelblue")
ax1.plot(epochs, val_losses,   label="Val Loss",   color="orange")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
ax1.set_title("Training and Validation Loss")
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(epochs, val_accs, color="green")
ax2.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
ax2.set_title("Validation Accuracy")
ax2.set_ylim(0.9, 1.01); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/fig2_training_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("图2已保存")

# ─────────────────────────────────────────
# 图3：准确率 & 有序相概率 随温度变化
# ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(T_test, prob_list, 'o-', color="steelblue", label="P(ordered phase)", linewidth=2)
ax.axvline(Tc, color="red", linestyle="--", linewidth=1.5, label=f"Analytical $T_c$={Tc}")
ax.set_xlabel("Temperature $T$ ($J/k_B$)", fontsize=12)
ax.set_ylabel("Probability of Ordered Phase", fontsize=12)
ax.set_title("CNN Output vs Temperature", fontsize=13)
ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/fig3_acc_vs_T.png", dpi=150, bbox_inches="tight")
plt.show()
print("图3已保存")

# ─────────────────────────────────────────
# 图4：混淆矩阵（用训练好的数据）
# ─────────────────────────────────────────
configs_all = np.load("data/configs.npy")
labels_all  = np.load("data/labels.npy")
X_all = torch.tensor(configs_all).unsqueeze(1).to(device)
with torch.no_grad():
    preds_all = model(X_all).argmax(1).cpu().numpy()

cm = confusion_matrix(labels_all, preds_all)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ordered","Disordered"],
            yticklabels=["Ordered","Disordered"], ax=ax)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label", fontsize=11)
ax.set_title("Confusion Matrix", fontsize=12)
plt.tight_layout()
plt.savefig("results/fig4_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("图4已保存")
print("\n所有图表已保存至 results/ 目录")
