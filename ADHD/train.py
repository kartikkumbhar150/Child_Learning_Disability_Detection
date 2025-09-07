# train.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from model import CNNLSTM
from utils import zscore_normalize, to_torch_format

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    mean = np.load(os.path.join(DATA_DIR, "scaler_mean.npy"))
    std = np.load(os.path.join(DATA_DIR, "scaler_std.npy"))
    # normalize
    X_train = zscore_normalize(X_train, mean, std)
    X_test = zscore_normalize(X_test, mean, std)
    # convert to (N, channels, time)
    X_train = to_torch_format(X_train)
    X_test = to_torch_format(X_test)
    return X_train, y_train, X_test, y_test

def train():
    X_train, y_train, X_test, y_test = load_data()
    # tensors & loaders
    Xtr = torch.from_numpy(X_train)
    ytr = torch.from_numpy(y_train).long()
    Xte = torch.from_numpy(X_test)
    yte = torch.from_numpy(y_test).long()

    train_ds = TensorDataset(Xtr, ytr)
    test_ds = TensorDataset(Xte, yte)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128)

    model = CNNLSTM(n_channels=X_train.shape[1], n_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    best_val_acc = 0.0
    for epoch in range(1, 31):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        # validation
        model.eval()
        preds = []
        trues = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE)
                logits = model(xb)
                p = logits.argmax(dim=1).cpu().numpy()
                preds.extend(p.tolist())
                trues.extend(yb.numpy().tolist())
        val_acc = accuracy_score(trues, preds)
        scheduler.step(1 - val_acc)
        print(f"Epoch {epoch:02d} - loss: {total_loss/len(train_loader):.4f} - val_acc: {val_acc:.4f}")
        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pth"))
            print(f"Saved best model (val_acc={best_val_acc:.4f})")
    # final metrics
    print("Final val acc:", best_val_acc)
    # print full classification report
    print(classification_report(trues, preds, digits=4))
    print("Confusion matrix:\n", confusion_matrix(trues, preds))

if __name__ == "__main__":
    train()
