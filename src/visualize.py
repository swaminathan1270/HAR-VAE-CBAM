"""
Plotting utilities: training curves, confusion matrix, per-class
accuracy, and sample spectrograms.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import ACTIVITIES


def plot_training_curves(metrics, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("AM-DLFC Training Curves", fontsize=14, fontweight="bold")

    ax1.plot(metrics["epoch"], metrics["train_loss"], label="Train", linewidth=2)
    ax1.plot(metrics["epoch"], metrics["val_loss"], label="Val", linewidth=2, linestyle="--")
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(metrics["epoch"], metrics["train_acc"], label="Train", linewidth=2)
    ax2.plot(metrics["epoch"], metrics["val_acc"], label="Val", linewidth=2, linestyle="--")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved -> {path}")


def plot_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(18))
    cm_norm = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=ACTIVITIES, yticklabels=ACTIVITIES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion Matrix (Row-Normalised)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved -> {path}")


def plot_per_class_acc(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(18))
    pca = np.diag(cm) / (cm.sum(1) + 1e-8) * 100
    colors = plt.cm.RdYlGn(pca / 100)

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(ACTIVITIES, pca, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(pca.mean(), color="navy", linestyle="--", label=f"Mean: {pca.mean():.1f}%")
    ax.set(ylim=(0, 110), ylabel="Accuracy (%)", title="Per-Class Accuracy")
    ax.legend()
    for bar, v in zip(bars, pca):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Per-class accuracy saved -> {path}")


def plot_sample_spectrograms(acc_specs, gyro_specs, labels, path):
    """Visualize one accelerometer/gyroscope spectrogram sample."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    fig.suptitle(f"Sample Spectrograms - {ACTIVITIES[labels[0].item()]}",
                 fontsize=13, fontweight="bold")

    for ch in range(3):
        axes[0, ch].imshow(acc_specs[0, ch].numpy(), aspect="auto", origin="lower", cmap="viridis")
        axes[0, ch].set_title(f"Acc {'XYZ'[ch]}")
        axes[0, ch].axis("off")

        axes[1, ch].imshow(gyro_specs[0, ch].numpy(), aspect="auto", origin="lower", cmap="plasma")
        axes[1, ch].set_title(f"Gyro {'XYZ'[ch]}")
        axes[1, ch].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sample spectrograms saved -> {path}")
