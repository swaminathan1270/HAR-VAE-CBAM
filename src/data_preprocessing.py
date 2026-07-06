"""
Data loading and STFT spectrogram generation for KU-HAR.
Converts raw 1D accelerometer/gyroscope windows into 2D spectrograms.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from scipy.signal import stft
from tqdm import tqdm

from config import ACTIVITY_FOLDERS, ACTIVITIES, WORKING_DIR


def compute_spectrogram(signal, fs, n_fft, hop):
    """STFT magnitude spectrogram for one 1D signal -> (freq_bins, time_bins)."""
    _, _, Zxx = stft(signal, fs=fs, nperseg=n_fft, noverlap=n_fft - hop)
    return np.abs(Zxx).astype(np.float32)


def make_spectrogram_pair(window, fs, n_fft, hop):
    """
    Convert one window of shape (T, 6) into an (acc, gyro) spectrogram pair.
    Columns: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z.
    Returns two arrays of shape (3, freq_bins, time_bins).
    """
    acc_ch, gyro_ch = [], []
    for ch in range(3):
        acc_ch.append(compute_spectrogram(window[:, ch], fs, n_fft, hop))
        gyro_ch.append(compute_spectrogram(window[:, ch + 3], fs, n_fft, hop))
    return np.stack(acc_ch, 0), np.stack(gyro_ch, 0)


def minmax_norm(arr):
    """Normalize array to [0, 1]."""
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


def load_all_windows(cfg):
    """
    Load all KU-HAR CSVs, segment into fixed-size windows, convert to
    spectrograms, and cache the tensors to disk.

    Returns:
        acc_specs  : Tensor (N, 3, freq_bins, time_bins)
        gyro_specs : Tensor (N, 3, freq_bins, time_bins)
        labels     : Tensor (N,)
    """
    data_dir = cfg["data_dir"]
    win_size = cfg["window_size"]
    fs = cfg["fs"]
    n_fft = cfg["n_fft"]
    hop = cfg["hop_length"]
    smoke = cfg["smoke_test"]
    max_act = cfg.get("smoke_activities", len(ACTIVITY_FOLDERS))
    max_win = cfg.get("smoke_windows", None)

    all_acc, all_gyro, all_labels = [], [], []
    folder_items = list(ACTIVITY_FOLDERS.items())
    if smoke:
        folder_items = folder_items[:max_act]

    print(f"\nLoading data from: {data_dir}")
    print(f"STFT settings: n_fft={n_fft}, hop={hop}")
    print(f"Expected spec shape: ({n_fft // 2 + 1}, {win_size // hop})")

    for folder_name, label_id in tqdm(folder_items, desc="Activities"):
        act_dir = os.path.join(data_dir, folder_name)
        if not os.path.exists(act_dir):
            matches = glob.glob(os.path.join(data_dir, f"*{folder_name}*"))
            if matches:
                act_dir = matches[0]
            else:
                print(f" [!] Folder not found: {folder_name}")
                continue

        csv_files = sorted(glob.glob(os.path.join(act_dir, "*.csv")))
        if not csv_files:
            print(f" [!] No CSVs in {act_dir}")
            continue

        segments = []
        for fpath in csv_files:
            try:
                # KU-HAR CSVs have no header row.
                # Columns: time_acc, acc_x, acc_y, acc_z, time_gyro, gyro_x, gyro_y, gyro_z
                df = pd.read_csv(fpath, header=None)
                if df.shape[1] < 8:
                    continue

                df.columns = ["time_acc", "acc_x", "acc_y", "acc_z",
                              "time_gyro", "gyro_x", "gyro_y", "gyro_z"]
                df = df.apply(pd.to_numeric, errors="coerce").dropna()
                if len(df) < win_size:
                    continue

                # Drop time columns - constant sampling interval carries no signal
                data = df[["acc_x", "acc_y", "acc_z",
                           "gyro_x", "gyro_y", "gyro_z"]].values.astype(np.float32)
                segments.append(data)
            except Exception as e:
                print(f" [!] Error {fpath}: {e}")

        if not segments:
            continue

        concat = np.concatenate(segments, axis=0)
        n_win = len(concat) // win_size
        if smoke and max_win:
            n_win = min(n_win, max_win)

        w_acc, w_gyro = [], []
        for i in range(n_win):
            win = concat[i * win_size:(i + 1) * win_size]
            acc_s, g_s = make_spectrogram_pair(win, fs, n_fft, hop)
            w_acc.append(minmax_norm(acc_s))
            w_gyro.append(minmax_norm(g_s))

        all_acc.extend(w_acc)
        all_gyro.extend(w_gyro)
        all_labels.extend([label_id] * n_win)
        print(f" {folder_name:20s}: {n_win:>4d} windows")

    acc_specs = torch.from_numpy(np.stack(all_acc, 0))
    gyro_specs = torch.from_numpy(np.stack(all_gyro, 0))
    labels = torch.from_numpy(np.array(all_labels, dtype=np.int64))

    print(f"\nTotal windows : {len(labels):,}")
    print(f"acc_specs     : {acc_specs.shape}")
    print(f"gyro_specs    : {gyro_specs.shape}")
    print(f"Labels range  : {labels.min().item()} - {labels.max().item()}")

    print("\nSamples per class:")
    for i, act in enumerate(ACTIVITIES):
        count = (labels == i).sum().item()
        print(f"  {act:20s}: {count:>5d}")

    torch.save(acc_specs, WORKING_DIR + "acc_specs.pt")
    torch.save(gyro_specs, WORKING_DIR + "gyro_specs.pt")
    torch.save(labels, WORKING_DIR + "labels.pt")
    print(f"\nSpectrograms cached to {WORKING_DIR}")

    return acc_specs, gyro_specs, labels


class KUHARDataset(torch.utils.data.Dataset):
    """Simple paired dataset: (accel spectrogram, gyro spectrogram, label)."""

    def __init__(self, acc, gyro, labels):
        self.acc = acc
        self.gyro = gyro
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.acc[idx], self.gyro[idx], self.labels[idx]
