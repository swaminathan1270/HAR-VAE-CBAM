"""
Main pipeline: load data -> split before augmentation -> train FC-CVAEs
-> augment training set -> train AM-DLFC -> evaluate -> save plots.

Run with:  python main.py
"""

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from config import CONFIG, WORKING_DIR, RESULTS_DIR, ACTIVITIES
from data_preprocessing import load_all_windows, KUHARDataset
from cvae import FCCVAE, train_cvae, augment_with_cvae
from model import AMDLFC
from train import train_model
from visualize import (
    plot_training_curves, plot_confusion_matrix,
    plot_per_class_acc, plot_sample_spectrograms,
)


def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    print("=" * 60)
    print(" AM-DLFC + FC-CVAE PIPELINE (split before augmentation)")
    print("=" * 60)

    # 1. Load real data and build spectrograms
    acc_specs, gyro_specs, labels = load_all_windows(cfg)
    freq_bins, time_bins = acc_specs.shape[2], acc_specs.shape[3]
    print(f"\nSpectrogram shape: ({freq_bins}, {time_bins})")

    plot_sample_spectrograms(acc_specs, gyro_specs, labels,
                              RESULTS_DIR + "sample_spectrograms.png")

    # 2. Split BEFORE augmentation - critical for honest evaluation.
    #    Augmenting first would leak synthetic copies of validation
    #    samples into training.
    print("\nSplitting before augmentation (honest evaluation)...")
    n = len(labels)
    n_train = int(cfg["train_split"] * n)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    acc_train, gyro_train, labels_train = acc_specs[train_idx], gyro_specs[train_idx], labels[train_idx]
    acc_val, gyro_val, labels_val = acc_specs[val_idx], gyro_specs[val_idx], labels[val_idx]
    print(f" Real train: {len(labels_train):,} | Real val: {len(labels_val):,} (never augmented)")

    # 3. Train FC-CVAEs on training data only
    cvae_acc = FCCVAE(3, cfg["vae_latent_dim"], freq_bins, time_bins, cfg["num_classes"]).to(device)
    cvae_gyro = FCCVAE(3, cfg["vae_latent_dim"], freq_bins, time_bins, cfg["num_classes"]).to(device)
    cvae_acc = train_cvae(cvae_acc, acc_train, labels_train, cfg, "Accelerometer", device)
    cvae_gyro = train_cvae(cvae_gyro, gyro_train, labels_train, cfg, "Gyroscope", device)

    # 4. Augment training data only
    print("\nAugmenting training data only...")
    aug_n = cfg["vae_augment_n"]
    acc_aug, labels_aug = augment_with_cvae(cvae_acc, acc_train, labels_train, aug_n, device)
    gyro_aug, _ = augment_with_cvae(cvae_gyro, gyro_train, labels_train, aug_n, device)
    print(f" Train: {len(labels_train):,} real -> {len(labels_aug):,} augmented")

    # 5. Build loaders
    train_ds = KUHARDataset(acc_aug, gyro_aug, labels_aug)
    val_ds = KUHARDataset(acc_val, gyro_val, labels_val)
    bs = cfg["batch_size"]
    train_loader = DataLoader(train_ds, bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, bs, shuffle=False, num_workers=2, pin_memory=True)
    print(f"\nTrain loader: {len(train_ds):,} | Val loader: {len(val_ds):,} (real only)")

    # 6. Train AM-DLFC
    model = AMDLFC(in_ch=3, num_classes=cfg["num_classes"]).to(device)
    model, metrics = train_model(model, train_loader, val_loader, cfg, device)
    model.load_state_dict(torch.load(cfg["model_path"], map_location=device, weights_only=True))

    # 7. Final evaluation on real validation data
    print("\nRunning final evaluation...")
    model.eval()
    y_pred, y_true = [], []
    with torch.no_grad():
        for acc, gyro, lbl in val_loader:
            out = model(acc.to(device), gyro.to(device))
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_true.extend(lbl.numpy())
    y_pred, y_true = np.array(y_pred), np.array(y_true)

    # 8. Save results
    plot_training_curves(metrics, RESULTS_DIR + "training_curves.png")
    plot_confusion_matrix(y_true, y_pred, RESULTS_DIR + "confusion_matrix.png")
    plot_per_class_acc(y_true, y_pred, RESULTS_DIR + "per_class_accuracy.png")

    report = classification_report(y_true, y_pred, target_names=ACTIVITIES, zero_division=0)
    with open(RESULTS_DIR + "classification_report.txt", "w") as f:
        f.write(report)
    print("\n" + report)

    best_val = max(metrics["val_acc"])
    print("=" * 60)
    print(f" Best Val Accuracy : {best_val:.2f}%")
    print(f" Results saved to  : {RESULTS_DIR}")
    print(f" Models saved to   : {WORKING_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main(CONFIG)
