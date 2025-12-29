import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os
import zipfile


# =====================================================
# 1. 数据读取（路径不可改）
# =====================================================
train_dir = "/media/zichen/E/bohrium/dna/dataset_v1/train.csv"
df_train = pd.read_csv(train_dir)


# =====================================================
# 2. DNA One-hot 编码（替代 baseline 的 ordinal encoder）
# =====================================================
base2idx = {"a":0, "c":1, "g":2, "t":3}

def one_hot_encode(seq):
    seq = seq.lower()
    arr = np.zeros((8,4), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, base2idx[ch]] = 1.0
    return arr  # shape (8,4)


class DNADataset(Dataset):
    def __init__(self, df, train=True):
        self.X = np.stack([one_hot_encode(s) for s in df.iloc[:,0]])
        self.train = train
        if train:
            self.y = df["E-score"].values.astype(np.float32)
        else:
            self.y = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = torch.tensor(self.X[idx]).permute(1,0)  # (4,8)
        if self.train:
            return X, torch.tensor(self.y[idx])
        return X


# =====================================================
# 3. 建立 CNN 回归模型
# =====================================================
class CNNRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(4, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(32, 1)

    def forward(self, x):  # x: (B,4,8)
        x = self.cnn(x)    # (B,32,1)
        x = x.squeeze(-1)  # (B,32)
        return self.fc(x).squeeze(-1)


# =====================================================
# 4. 构建训练集
# =====================================================
train_ds = DNADataset(df_train, train=True)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)


# =====================================================
# 5. 训练模型
# =====================================================

# 记录最优参数
best_loss = float("inf")
best_state = None

model = CNNRegressor()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 100
best_loss = float("inf")
best_state = None

for ep in range(epochs):
    for X, y in train_loader:
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()

    print(f"Epoch {ep+1}/{epochs}, Loss = {loss.item():.4f}")

    # ====== Save best model ======
    if loss.item() < best_loss:
        best_loss = loss.item()
        best_state = model.state_dict()

# ====== Load best model ======
model.load_state_dict(best_state)


# =====================================================
# 6. make_label（与 baseline 完全一致）
# =====================================================
def make_label(y, threshold=None, per=99):
    if threshold is None:
        threshold = np.percentile(y, per)
    labels = np.where(y >= threshold, 1, 0)
    return labels, threshold

# =====================================================
# 7. 训练集上预测得到 top1% 阈值
# =====================================================
# 使用真实训练集 E-score 获取 top1% 阈值
y_train_real = df_train["E-score"].values
labels_train, threshold = make_label(y_train_real)

print("Top1% threshold =", threshold)


# =====================================================
# 8. 读取测试集（路径保持 baseline）
# =====================================================

DATA_PATH = "/media/zichen/E/bohrium/dna/dataset_v1/"


'''if os.environ.get("DATA_PATH"):
    DATA_PATH = os.environ.get("DATA_PATH") + "/"
else:
    print("Baseline运行时无法读取测试集，此报错正常")
    print("When baseline is running, this error is normal.")
    DATA_PATH = ""
'''

df_testA = pd.read_csv(DATA_PATH + "testA.csv")
df_testB = pd.read_csv(DATA_PATH + "testB.csv")


# =====================================================
# 9. 预测 TestA / TestB
# =====================================================
testA_ds = DNADataset(df_testA, train=False)
testB_ds = DNADataset(df_testB, train=False)

def predict(ds, threshold):
    X = torch.tensor(ds.X).permute(0,2,1)
    with torch.no_grad():
        scores = model(X).numpy()
    return (scores >= threshold).astype(int)

y_predA = predict(testA_ds, threshold)
y_predB = predict(testB_ds, threshold)


# =====================================================
# 10. 写出 submissionA.csv / submissionB.csv（保持 baseline）
# =====================================================
pd.DataFrame(y_predA).to_csv("submissionA.csv", header=False, index=False)
pd.DataFrame(y_predB).to_csv("submissionB.csv", header=False, index=False)


# =====================================================
# 11. 打包成 submission.zip（保持 baseline）
# =====================================================
files_to_zip = ["submissionA.csv", "submissionB.csv"]
zip_filename = "submission.zip"

with zipfile.ZipFile(zip_filename, "w") as zipf:
    for file in files_to_zip:
        zipf.write(file, os.path.basename(file))

print(f"{zip_filename} is created successfully!")
