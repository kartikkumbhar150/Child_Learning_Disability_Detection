# predict.py
import os
import numpy as np
from scipy.io import loadmat
import torch
import json
from model import CNNLSTM
from utils import zscore_normalize, to_torch_format

DATA_DIR = "data"
MODEL_DIR = "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = 128

def load_model():
    mean = np.load(os.path.join(DATA_DIR, "scaler_mean.npy"))
    std = np.load(os.path.join(DATA_DIR, "scaler_std.npy"))
    model = CNNLSTM(n_channels=19, n_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_model.pth"), map_location=DEVICE))
    model.eval()
    return model, mean, std

def matfile_to_segments(file_path, window_size=WINDOW_SIZE):
    data = loadmat(file_path)
    key = [k for k in data.keys() if not k.startswith("__")][0]
    eeg = data[key]
    if eeg.shape[0] < eeg.shape[1]:
        eeg = eeg.T
    segments = []
    for i in range(0, eeg.shape[0] - window_size + 1, window_size):
        segments.append(eeg[i:i+window_size, :].astype(np.float32))
    return np.array(segments)

def predict_file(file_path):
    model, mean, std = load_model()
    segs = matfile_to_segments(file_path)
    if segs.size == 0:
        raise ValueError("No segments extracted. Check window size / recording length.")
    # normalize and format
    segs_norm = zscore_normalize(segs, mean, std)
    segs_t = to_torch_format(segs_norm)  # (N, channels, time)
    tensor = torch.from_numpy(segs_t).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    # segment-level predictions
    seg_preds = probs.argmax(axis=1)
    seg_prob_ADHD = probs[:,1]  # ADHD probability per segment
    # subject-level aggregation (mean probability)
    mean_prob = float(seg_prob_ADHD.mean())
    pred_label = int(mean_prob >= 0.5)
    report = {
        "file": os.path.basename(file_path),
        "segments_used": int(segs.shape[0]),
        "mean_adhd_probability": mean_prob,
        "prediction_label": int(pred_label),  # 1 -> ADHD, 0 -> Control
        "segment_level_stats": {
            "mean_prob": float(seg_prob_ADHD.mean()),
            "std_prob": float(seg_prob_ADHD.std()),
            "min_prob": float(seg_prob_ADHD.min()),
            "max_prob": float(seg_prob_ADHD.max())
        }
    }
    return report, probs, segs

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", required=True, help="Path to .mat file to predict")
    args = parser.parse_args()
    rep, probs, segs = predict_file(args.mat)
    print(json.dumps(rep, indent=2))
