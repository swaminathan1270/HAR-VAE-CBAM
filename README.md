# Multimodal Variational Attention Network for Sensor-Based Human Activity Recognition

A deep learning framework for Human Activity Recognition (HAR) from wearable
accelerometer and gyroscope data. This project extends the **AM-DLFC**
(Attention-Mechanism-Based Deep Learning Feature Combination) architecture
with a **Fully Connected Conditional Variational Autoencoder (FC-CVAE)** for
class-conditional data augmentation, addressing class imbalance and the lack
of probabilistic latent feature learning in prior deterministic CNN models.

> Final-year B.Tech CSE project, School of Computing, SASTRA Deemed to be
> University (2025–26).

## Overview

Raw 1D accelerometer/gyroscope signals are converted into 2D spectrograms via
Short-Time Fourier Transform (STFT), then processed through dual
modality-specific CNN pipelines — one for accelerometer, one for gyroscope —
each embedded with **Convolutional Block Attention Modules (CBAM)** for
channel- and spatial-wise feature refinement. The two modalities are fused
and passed through shared classification blocks.

To combat class imbalance without leaking synthetic data into evaluation,
the dataset is split into train/validation **before** augmentation. An
FC-CVAE is trained only on the training split and used to generate
class-conditional synthetic spectrograms, expanding the effective training
set roughly threefold.

```
Raw signals → STFT spectrograms → CBAM-CNN (dual pipeline) → Fusion → Classifier
                                        ↑
                     FC-CVAE augments training spectrograms only
```

## Results

| Dataset  | Accuracy | Notes |
|----------|----------|-------|
| KU-HAR   | **97.55%** | vs. 96.86% baseline AM-DLFC |
| WISDM    | 93.62%   | accelerometer-only |
| UCI-HAR  | 93.00%   | |

Full per-class precision/recall/F1 breakdowns are in `docs/Thesis.pdf` and
`results/`.

Minor misclassifications persisted between physically or posturally similar
activities (e.g. pick / sit-up / run, sitting / standing / laying,
upstairs / downstairs), consistent with the literature on HAR class
ambiguity.

## Architecture highlights

- **Dual-pipeline CNN**: independent 6-block ConvNets for accelerometer and
  gyroscope, each with a CBAM module after every convolution.
- **Feature combination**: outputs of blocks 2+3 are summed, and likewise
  blocks 4+5, before pooling — improving gradient flow and multi-scale
  representation.
- **FC-CVAE augmentation**: a fully connected (not convolutional) conditional
  VAE, chosen because the spectrograms here are small enough that strided
  convolutions would destroy spatial information during encoding.
- **Leak-free evaluation**: train/val split happens before any augmentation,
  so validation accuracy reflects performance on entirely real, unseen data.

## Repository structure

```
HAR-VAE-CBAM/
├── src/
│   ├── config.py              # paths, hyperparameters, activity labels
│   ├── data_preprocessing.py  # CSV loading + STFT spectrogram generation
│   ├── cvae.py                # FC-CVAE model, training, augmentation
│   ├── cbam.py                # Channel + Spatial attention modules
│   ├── model.py                # AM-DLFC dual-pipeline CNN
│   ├── train.py                # AM-DLFC training loop
│   ├── visualize.py            # training curves, confusion matrix, plots
│   └── main.py                  # end-to-end pipeline entry point
├── results/                    # generated plots & classification reports
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/swaminathan1270/HAR-VAE-CBAM.git
cd HAR-VAE-CBAM
pip install -r requirements.txt
```

Download the [KU-HAR dataset](https://www.kaggle.com/datasets/sivavaish0204/ku-har)
(or your dataset of choice) and update `data_dir` in `src/config.py` to
point to it locally.

## Usage

```bash
cd src
python main.py
```

This will:
1. Load and window the raw sensor CSVs, generating STFT spectrograms.
2. Split into train/val (75/25) before any augmentation.
3. Train FC-CVAEs per modality and augment the training split only.
4. Train the AM-DLFC classifier for 200 epochs.
5. Save training curves, confusion matrix, per-class accuracy, and a
   classification report to `results/`.

For a fast sanity check on a subset of the data, set `"smoke_test": True`
in `src/config.py`.

## Datasets used

- **KU-HAR** — 21,020 windows, 18 activity classes, 90 participants, 100 Hz.
- **UCI-HAR** — 10,299 instances, 6 activity classes, 30 participants, 50 Hz.
- **WISDM** — 4,575 samples, 6 activity classes, 29 participants, 20 Hz
  (accelerometer only).

## Team & contributions

| Contributor | Contribution |
|---|---|
| Sivasubramaniyan C | FC-CVAE implementation for data augmentation; AM-DLFC model for KU-HAR and UCI-HAR |
| Swaminathan R | CBAM integration within the CNN architecture for spatial/channel-wise feature extraction |
| Shanthosh V | Data preprocessing; AM-DLFC and CBAM implementation for WISDM |

Supervised by Dr. Pasupathi T, Assistant Professor - III, School of Computing,
SASTRA Deemed to be University.

## License

This project is shared for academic and portfolio purposes. Feel free to
open an issue if you'd like to discuss the approach.
