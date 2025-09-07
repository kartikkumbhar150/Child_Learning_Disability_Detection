# data_loader.py
import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
import pickle

# Update this to your dataset root
BASE_DATA_DIR = "Dataset"  # expects subfolders: ADHD_part1, ADHD_part2, Control_part1, Control_part2
WINDOW_SIZE = 128  # samples per segment (1 second if 128Hz)

def load_all_mat_files(folder_path, label, window_size=WINDOW_SIZE):
    segments = []
    labels = []
    subject_ids = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith(".mat"):
            fp = os.path.join(folder_path, filename)
            data = loadmat(fp)
            # find non-meta key (variable name varies per file)
            key = [k for k in data.keys() if not k.startswith("__")][0]
            eeg = data[key]  # numpy array
            # Make sure shape is (time, channels)
            if eeg.shape[0] < eeg.shape[1]:
                eeg = eeg.T
            # segment into windows
            for i in range(0, eeg.shape[0] - window_size + 1, window_size):
                seg = eeg[i:i+window_size, :].astype(np.float32)
                segments.append(seg)
                labels.append(label)
                # use file-based subject id so we can do subject-wise split later
                subject_ids.append(os.path.splitext(filename)[0])
    return np.array(segments), np.array(labels), np.array(subject_ids)

def prepare_and_save(dataset_root=BASE_DATA_DIR, out_dir="data", test_size=0.2, random_state=42):
    os.makedirs(out_dir, exist_ok=True)
    # load four folders
    adhd1_X, adhd1_y, adhd1_s = load_all_mat_files(os.path.join(dataset_root, "ADHD_part1"), 1)
    adhd2_X, adhd2_y, adhd2_s = load_all_mat_files(os.path.join(dataset_root, "ADHD_part2"), 1)
    ctl1_X, ctl1_y, ctl1_s = load_all_mat_files(os.path.join(dataset_root, "Control_part1"), 0)
    ctl2_X, ctl2_y, ctl2_s = load_all_mat_files(os.path.join(dataset_root, "Control_part2"), 0)

    X = np.concatenate([adhd1_X, adhd2_X, ctl1_X, ctl2_X], axis=0)
    y = np.concatenate([adhd1_y, adhd2_y, ctl1_y, ctl2_y], axis=0)
    subject_ids = np.concatenate([adhd1_s, adhd2_s, ctl1_s, ctl2_s], axis=0)

    print("Total segments:", X.shape, "Labels:", y.shape)

    # split **by subject** for realistic evaluation: ensure subjects don't leak between train/test
    # we'll take unique subject_ids, split them, then map segments to that split
    unique_subjects = np.unique(subject_ids)
    train_subs, test_subs = train_test_split(unique_subjects, test_size=test_size, random_state=random_state, stratify=None)

    train_mask = np.isin(subject_ids, train_subs)
    test_mask = np.isin(subject_ids, test_subs)

    X_train, y_train, subj_train = X[train_mask], y[train_mask], subject_ids[train_mask]
    X_test, y_test, subj_test = X[test_mask], y[test_mask], subject_ids[test_mask]

    # channel-wise standardization parameters computed from train set
    # X shape: (N, time, channels)
    mean = X_train.mean(axis=(0,1))   # per-channel mean
    std = X_train.std(axis=(0,1))     # per-channel std (avoid zero)
    std[std == 0] = 1.0

    # save raw splits and scaler
    np.save(os.path.join(out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "subjects_train.npy"), subj_train)

    np.save(os.path.join(out_dir, "X_test.npy"), X_test)
    np.save(os.path.join(out_dir, "y_test.npy"), y_test)
    np.save(os.path.join(out_dir, "subjects_test.npy"), subj_test)

    np.save(os.path.join(out_dir, "scaler_mean.npy"), mean)
    np.save(os.path.join(out_dir, "scaler_std.npy"), std)

    print("Saved preprocessed numpy files to", out_dir)

if __name__ == "__main__":
    prepare_and_save()
