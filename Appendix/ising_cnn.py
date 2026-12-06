import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────
# 超参数
# ─────────────────────────────────────────
BATCH_SIZE  = 64
EPOCHS      = 20
LR          = 1e-3
TRAIN_RATIO = 0.8
SEED        = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ─────────────────────────────────────────
# 数据集
# ─────────────────────────────────────────
class IsingDataset(Dataset):
    def __init__(self, configs, labels):
        # configs: (N, L, L) -> (N, 1, L, L)
        self.X = torch.tensor(configs).unsqueeze(1)
        self.y = torch.tensor(labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ─────────────────────────────────────────
# CNN模型
# ─────────────────────────────────────────
class IsingCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32 -> 16

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16 -> 8

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ─────────────────────────────────────────
# 加载数据
# ─────────────────────────────────────────
configs = np.load("data/configs.npy")
labels  = np.load("data/labels.npy")

dataset = IsingDataset(configs, labels)
n_train = int(len(dataset) * TRAIN_RATIO)
n_val   = len(dataset) - n_train
train_set, val_set = random_split(dataset, [n_train, n_val],
                                   generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)
print(f"训练集: {n_train}, 验证集: {n_val}")

# ─────────────────────────────────────────
# 训练
# ─────────────────────────────────────────
model     = IsingCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

train_losses, val_losses, val_accs = [], [], []

for epoch in range(1, EPOCHS + 1):
    # --- 训练 ---
    model.train()
    running_loss = 0.0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(y)
    train_loss = running_loss / n_train

    # --- 验证 ---
    model.eval()
    val_loss, correct = 0.0, 0
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            out  = model(X)
            val_loss += criterion(out, y).item() * len(y)
            correct  += (out.argmax(1) == y).sum().item()
    val_loss /= n_val
    val_acc   = correct / n_val

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    scheduler.step()

    print(f"Epoch {epoch:2d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | "
          f"Val Acc: {val_acc:.4f}")

# ─────────────────────────────────────────
# 保存模型和训练曲线数据
# ─────────────────────────────────────────
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/cnn_model.pth")
np.save("results/train_losses.npy", np.array(train_losses))
np.save("results/val_losses.npy",   np.array(val_losses))
np.save("results/val_accs.npy",     np.array(val_accs))

# ─────────────────────────────────────────
# 绘制训练曲线
# ─────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(train_losses, label="Train Loss")
ax1.plot(val_losses,   label="Val Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True)

ax2.plot(val_accs, color="green")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Validation Accuracy")
ax2.set_ylim(0, 1)
ax2.grid(True)

plt.tight_layout()
plt.savefig("results/training_curve.png", dpi=150)
plt.show()
print(f"\n训练完成！最终验证准确率: {val_accs[-1]:.4f}")
print("模型已保存至 results/cnn_model.pth")
