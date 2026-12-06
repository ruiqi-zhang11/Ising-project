import numpy as np
import os

# ─────────────────────────────────────────
# 参数设置
# ─────────────────────────────────────────
L = 32                # 格子边长 (L x L)
J = 1.0               # 耦合常数
T_low  = np.linspace(1.0, 2.0, 8)   # 有序相温度区间
T_high = np.linspace(2.5, 4.0, 8)   # 无序相温度区间
T_all  = np.concatenate([T_low, T_high])

N_configs   = 500     # 每个温度生成的构型数
N_warmup    = 5000    # 热化步数（丢弃）
N_sweep     = 200     # 每次采样间隔的 MC 步数（1步=L*L次flip尝试）
Tc          = 2.269   # 解析临界温度

# ─────────────────────────────────────────
# Metropolis 单步更新
# ─────────────────────────────────────────
def metropolis_sweep(spin, T, J):
    """对整个格子做 L*L 次随机flip尝试"""
    L = spin.shape[0]
    for _ in range(L * L):
        i = np.random.randint(L)
        j = np.random.randint(L)
        # 周期边界条件下的最近邻之和
        neighbors = (spin[(i+1)%L, j] + spin[(i-1)%L, j] +
                     spin[i, (j+1)%L] + spin[i, (j-1)%L])
        dE = 2 * J * spin[i, j] * neighbors
        if dE < 0 or np.random.rand() < np.exp(-dE / T):
            spin[i, j] *= -1
    return spin

# ─────────────────────────────────────────
# 生成数据
# ─────────────────────────────────────────
def generate_dataset(T_list, N_configs, N_warmup, N_sweep, L, J):
    configs = []
    labels  = []
    temps   = []

    for T in T_list:
        label = 0 if T < Tc else 1   # 0=有序相, 1=无序相
        # 随机初始化自旋
        spin = np.random.choice([-1, 1], size=(L, L))

        # 热化
        for _ in range(N_warmup):
            spin = metropolis_sweep(spin, T, J)

        # 采样
        for _ in range(N_configs):
            for _ in range(N_sweep):
                spin = metropolis_sweep(spin, T, J)
            configs.append(spin.copy())
            labels.append(label)
            temps.append(T)

        print(f"T={T:.3f} (label={label}) done, |M|={np.abs(spin.mean()):.3f}")

    configs = np.array(configs, dtype=np.float32)   # (N, L, L)
    labels  = np.array(labels,  dtype=np.int64)
    temps   = np.array(temps,   dtype=np.float32)
    return configs, labels, temps

# ─────────────────────────────────────────
# 主程序
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("开始生成数据...")
    print(f"格子大小: {L}x{L}, 每温度采样: {N_configs} 个构型")
    print(f"温度列表: {T_all}\n")

    configs, labels, temps = generate_dataset(
        T_all, N_configs, N_warmup, N_sweep, L, J
    )

    os.makedirs("data", exist_ok=True)
    np.save("data/configs.npy", configs)
    np.save("data/labels.npy",  labels)
    np.save("data/temps.npy",   temps)

    print(f"\n数据生成完毕！")
    print(f"configs shape: {configs.shape}")  # (8000, 32, 32)
    print(f"labels  shape: {labels.shape}")
    print(f"有序相样本数: {(labels==0).sum()}, 无序相样本数: {(labels==1).sum()}")
    print("已保存至 data/ 目录")
