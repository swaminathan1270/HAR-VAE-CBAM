"""
Configuration for AM-DLFC + FC-CVAE HAR pipeline (KU-HAR dataset).
Edit DATA_PATH to point at your local copy of the dataset.
"""

import os

WORKING_DIR = "./working/"
RESULTS_DIR = "./results/"
os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CONFIG = {
    # Paths
    "data_dir": "./data/KU-HAR/1.Raw_time_domian_data/",
    "results_dir": RESULTS_DIR,
    "model_path": WORKING_DIR + "am_dlfc_best.pth",

    # Signal / STFT settings
    "fs": 100,           # sampling rate (Hz)
    "window_size": 300,  # 3s x 100Hz = 300 samples per window
    "n_fft": 16,         # freq_bins = n_fft // 2 + 1 = 9
    "hop_length": 2,     # time_bins = window_size / hop = 150

    # FC-CVAE hyperparameters
    "vae_latent_dim": 64,
    "vae_epochs": 100,
    "vae_batch_size": 128,
    "vae_lr": 1e-3,
    "vae_beta": 0.1,       # weight on KL term (recon dominates)
    "vae_augment_n": 2,    # synthetic samples generated per real sample

    # AM-DLFC training hyperparameters
    "model_epochs": 200,
    "batch_size": 128,
    "lr": 1e-4,
    "train_split": 0.75,
    "num_classes": 18,

    # Smoke-test mode (quick pipeline check on a subset of data)
    "smoke_test": False,
    "smoke_activities": 2,
    "smoke_windows": 10,
    "smoke_vae_epochs": 3,
    "smoke_model_epochs": 5,
}

# KU-HAR activity folder names -> class index
ACTIVITY_FOLDERS = {
    "0.Stand": 0, "1.Sit": 1, "2.Talk-sit": 2, "3.Talk-stand": 3,
    "4.Stand-sit": 4, "5.Lay": 5, "6.Lay-stand": 6, "7.Pick": 7,
    "8.Jump": 8, "9.Push-up": 9, "10.Sit-up": 10, "11.Walk": 11,
    "12.Walk-backwards": 12, "13.Walk-circle": 13, "14.Run": 14,
    "15.Stair-up": 15, "16.Stair-down": 16, "17.Table-tennis": 17,
}

ACTIVITIES = [
    "Stand", "Sit", "Talk-sit", "Talk-stand", "Stand-sit",
    "Lay", "Lay-stand", "Pick", "Jump", "Push-up", "Sit-up",
    "Walk", "Walk-backwards", "Walk-circle", "Run",
    "Stair-up", "Stair-down", "Table-tennis",
]
