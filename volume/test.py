import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os


# ---------------- PyTorch 回归模型 ---------------- #
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


# ------ calculate_volume：基于训练好的模型计算一个标量 v ------ #
def calculate_volume(data):
    """
    baseline 要求 calculate_volume 返回一个标量 v。
    我们这里让它返回：模型预测的 C 的平均值。
    """
    x = torch.tensor(data['x'].values, dtype=torch.float32).view(-1, 1)
    with torch.no_grad():
        pred = model(x).numpy().flatten()
    return float(pred.mean())   # baseline 需要单个数值


if __name__ == '__main__':

    # ------------ 读取训练集，不修改 ---------------- #
    train_path = "/media/zichen/E/bohrium/volume/train_v1/C_train.csv"
    data_train = pd.read_csv(train_path)

    # -------------- 使用训练集训练模型 ---------------- #
    X_train = torch.tensor(data_train['x'].values, dtype=torch.float32).view(-1, 1)
    y_train = torch.tensor(data_train['C'].values, dtype=torch.float32).view(-1, 1)

    global model
    model = MLP()

    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    # ----------- 训练模型（小数据几百轮即可） ---------- #
    for epoch in range(500):
        pred = model(X_train)
        loss = loss_fn(pred, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # ------------------ 训练集推理 ------------------ #
    v_train = calculate_volume(data_train)


    # ------------------ 测试集读取逻辑 (baseline 必须保留) ------------------ #
    DATA_PATH = "/media/zichen/E/bohrium/volume/train_v1/"

    data_testA = pd.read_csv(DATA_PATH + "C_testA.csv")
    data_testB = pd.read_csv(DATA_PATH + "C_testB.csv")

    # ------------------ 测试集推理 ------------------ #
    v_testA = calculate_volume(data_testA)
    v_testB = calculate_volume(data_testB)

    v = [v_train, v_testA, v_testB]

    # --------- 保存 submission.csv（baseline 要求） -------- #
    df_params = pd.DataFrame({'v': v})
    print(df_params)
    df_params.to_csv("submission.csv", index=False)
