import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import zipfile
import random

# -------------------------
# 超参数（按需调整）
# -------------------------
SEED = 42
BATCH_SIZE = 256
EPOCHS = 100
LR = 1e-3
PATIENCE = 8   # early stopping patience on val
VAL_RATIO = 0.1
USE_PHYSIC = True   # 是否把碱基物化性质加入特征（示例）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 固定随机种子（可复现）
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# -------------------------
# 1) 读取训练数据（路径保持不变）
# -------------------------
train_dir = "/media/zichen/E/bohrium/dna/dataset_v1/train.csv"
df_train = pd.read_csv(train_dir)

# -------------------------
# 2) 可选的碱基物化性质（示例）
# 若 USE_PHYSIC=True，会把每个碱基映射到一个数值向量并与 one-hot 拼接。
# 下面为映射
# -------------------------

physicochemical = {
    "a": [-7.9, 1.41, 135],
    "c": [-8.5, 1.50, 111],
    "g": [-8.0, 1.66, 151],
    "t": [-7.2, 1.31, 126]
}
# -------------------------
# 3) 编码 & Dataset（保持序列长度 8）
# -------------------------
base2idx = {"a":0, "c":1, "g":2, "t":3}


def one_hot_encode(seq):
    seq = seq.lower()
    if USE_PHYSIC:
        arr = np.zeros((8, 7), dtype=np.float32)  # 4 + 3
    else:
        arr = np.zeros((8, 4), dtype=np.float32)

    for i, ch in enumerate(seq):
        # one-hot
        arr[i, base2idx[ch]] = 1.0
        
        # physicochemical
        if USE_PHYSIC:
            arr[i, 4:] = physicochemical[ch]

    return arr

def encode_onehot_and_phys(seq, use_physic=False):
    seq = seq.lower()
    onehot = np.zeros((8,4), dtype=np.float32)   # (L,4)

    if use_physic:
        phys = np.zeros((8,3), dtype=np.float32)  # 3 维物化性质
    else:
        phys = None

    for i, ch in enumerate(seq):
        onehot[i, base2idx[ch]] = 1.0
        if use_physic:
            phys[i,:] = np.array(physicochemical[ch], dtype=np.float32)

    if use_physic:
        return np.concatenate([onehot, phys], axis=1)  # (8, 4+3=7)
    else:
        return onehot

class DNADatasetStrong(Dataset):
    def __init__(self, df, use_physic=False, train=True):
        self.use_physic = use_physic
        self.seqs = df.iloc[:,0].values
        self.X = np.stack([encode_onehot_and_phys(s, use_physic) for s in self.seqs])  # (N, L, C)
        self.train = train
        if train:
            self.y = df["E-score"].values.astype(np.float32)
        else:
            self.y = None
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        # permute -> (channels, length)
        x = torch.tensor(self.X[idx]).permute(1,0).float()  # (C, L)
        if self.train:
            return x, torch.tensor(self.y[idx]).float()
        return x

# -------------------------
# 4) 模型：Multi-scale CNN -> residual blocks -> BiLSTM -> Attention Pooling -> FC
# 说明：
#  - 支持 variable input channels = 4 或 4+P（physic）
#  - 用多尺度 conv (kernel 3,5,7) 捕捉不同 motif 长度
# -------------------------

# 匹配使用物化参数时的输入维度
input_dim = 7 if USE_PHYSIC else 4

class MultiConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_sizes=(3,5,7)):
        super().__init__()
        layers = []
        # parallel convs then concat
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, k, padding=k//2),
                nn.ReLU()
            )
            for k in kernel_sizes
        ])
        self.out_ch = out_ch * len(kernel_sizes)
    def forward(self, x):
        # x: (B, C, L)
        feats = [c(x) for c in self.convs]   # each (B, out_ch, L)
        return torch.cat(feats, dim=1)       # (B, out_ch * K, L)

class ResidualConv(nn.Module):
    def __init__(self, ch, kernel=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=kernel//2),
            nn.ReLU(),
            nn.Conv1d(ch, ch, kernel, padding=kernel//2),
            nn.ReLU()
        )
    def forward(self,x):
        return x + self.net(x)

class AttentionPool1D(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv1d(in_dim, in_dim//4 if in_dim//4>0 else 1, 1),
            nn.Tanh(),
            nn.Conv1d(in_dim//4 if in_dim//4>0 else 1, 1, 1)
        )
    def forward(self, x):
        # x: (B, C, L)
        scores = self.att(x)            # (B,1,L)
        scores = scores.squeeze(1)      # (B,L)
        weights = torch.softmax(scores, dim=-1)  # (B,L)
        # weighted sum over length dim
        out = torch.sum(x * weights.unsqueeze(1), dim=2)  # (B, C)
        return out

class CNN_BiLSTM_Attn(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # multi-scale conv -> reduce channels
        self.multiconv = MultiConvBlock(in_channels, out_ch=32, kernel_sizes=(3,5,7))  # out ch = 32*3=96
        self.reduce = nn.Conv1d(self.multiconv.out_ch, 64, kernel_size=1)  # -> (B,64,L)
        self.res1 = ResidualConv(64, kernel=3)
        self.res2 = ResidualConv(64, kernel=3)

        # BiLSTM expects (B, L, feat) -> we'll permute
        self.bilstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1,
                              batch_first=True, bidirectional=True)  # output feat dim = 128

        # attention pooling on L after LSTM (we'll transpose back to (B, C, L))
        self.attn_pool = AttentionPool1D(128)

        # final head
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B, C_in, L)
        x = self.multiconv(x)      # (B, 96, L)
        x = self.reduce(x)         # (B, 64, L)
        x = self.res1(x)           # (B, 64, L)
        x = self.res2(x)           # (B, 64, L)
        # prepare for LSTM: (B, L, feat)
        x_lstm = x.permute(0, 2, 1)  # (B, L, 64)
        out_lstm, _ = self.bilstm(x_lstm)  # (B, L, 128)
        # attn pooling: need (B, C, L)
        out_for_pool = out_lstm.permute(0, 2, 1)  # (B, 128, L)
        pooled = self.attn_pool(out_for_pool)    # (B, 128)
        out = self.head(pooled).squeeze(-1)      # (B,)
        return out

# -------------------------
# 5) 构造 dataset / split / dataloaders
# -------------------------
dataset = DNADatasetStrong(df_train, use_physic=USE_PHYSIC, train=True)
N = len(dataset)
n_val = int(N * VAL_RATIO)
n_train = N - n_val
train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# -------------------------
# 6) 初始化模型、优化器、scheduler
# -------------------------
in_channels = dataset.X.shape[2]  # 因为 dataset.X: (N, L, C) -> C = dataset.X.shape[2]
model = CNN_BiLSTM_Attn(input_dim).to(DEVICE)
optim = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.5, patience=3)
loss_fn = nn.MSELoss()

# -------------------------
# 7) 训练循环：记录 val loss 最优的 best model（early stopping）
# -------------------------
best_val = float("inf")
best_state = None
patience_cnt = 0

for ep in range(1, EPOCHS+1):
    model.train()
    train_losses = []
    for Xb, yb in train_loader:
        Xb = Xb.to(DEVICE); yb = yb.to(DEVICE)
        optim.zero_grad()
        pred = model(Xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optim.step()
        train_losses.append(loss.item())
    avg_train = np.mean(train_losses)

    # 验证
    model.eval()
    val_losses = []
    with torch.no_grad():
        for Xv, yv in val_loader:
            Xv = Xv.to(DEVICE); yv = yv.to(DEVICE)
            pv = model(Xv)
            val_losses.append(loss_fn(pv, yv).item())
    avg_val = np.mean(val_losses)

    print(f"Epoch {ep}/{EPOCHS}  train_loss={avg_train:.6f}  val_loss={avg_val:.6f}")

    scheduler.step(avg_val)

    # best model 保存 & early stopping
    if avg_val < best_val - 1e-8:
        best_val = avg_val
        best_state = model.state_dict()
        patience_cnt = 0
        print(f"  -> New best val {best_val:.6f}, saving state.")
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"Early stopping triggered (patience={PATIENCE}).")
            break

# load best
if best_state is not None:
    model.load_state_dict(best_state)

# -------------------------
# 8) threshold 由真实训练集 y_train 计算（正确做法）
# -------------------------
# df_train 已加载，直接用真实 E-score
threshold = np.percentile(df_train["E-score"].values, 99)
print("Top1% threshold (from true y_train) =", threshold)

# -------------------------
# 9) 预测 testA/testB（保持原始 I/O 路径形式）
# -------------------------
DATA_PATH = "/media/zichen/E/bohrium/dna/dataset_v1/"

df_testA = pd.read_csv(DATA_PATH + "testA.csv")
df_testB = pd.read_csv(DATA_PATH + "testB.csv")

testA_ds = DNADatasetStrong(df_testA, use_physic=USE_PHYSIC, train=False)
testB_ds = DNADatasetStrong(df_testB, use_physic=USE_PHYSIC, train=False)

def predict_and_label(ds):
    model.eval()
    Xall = torch.tensor(ds.X).permute(0,2,1).to(DEVICE)  # (N, C, L)
    with torch.no_grad():
        scores = model(Xall).cpu().numpy()
    labels = (scores >= threshold).astype(int)
    return labels

yA = predict_and_label(testA_ds)
yB = predict_and_label(testB_ds)

pd.DataFrame(yA).to_csv("submissionA.csv", header=False, index=False)
pd.DataFrame(yB).to_csv("submissionB.csv", header=False, index=False)

# -------------------------
# 10) 打包 submission.zip（保持 baseline）
# -------------------------
files_to_zip = ["submissionA.csv", "submissionB.csv"]
zip_filename = "submission.zip"
with zipfile.ZipFile(zip_filename, "w") as zf:
    for f in files_to_zip:
        zf.write(f, os.path.basename(f))
print("Created", zip_filename)
