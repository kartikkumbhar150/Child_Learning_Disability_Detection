# evaluate.py
import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from model import CNNLSTM
from utils import zscore_normalize, to_torch_format

DATA_DIR = "data"
MODEL_DIR = "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate():
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    mean = np.load(os.path.join(DATA_DIR, "scaler_mean.npy"))
    std = np.load(os.path.join(DATA_DIR, "scaler_std.npy"))

    X_test = zscore_normalize(X_test, mean, std)
    X_test = to_torch_format(X_test)
    Xte = torch.from_numpy(X_test).to(DEVICE)
    model = CNNLSTM(n_channels=X_test.shape[1], n_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_model.pth"), map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        logits = model(Xte).cpu().numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        preds = logits.argmax(axis=1)
    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC AUC (one-vs-rest if applicable):", roc_auc_score(y_test, probs[:,1]))
    print(classification_report(y_test, preds, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

if __name__ == "__main__":
    evaluate()
