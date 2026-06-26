# CodeAlpha Task :CodeAlpha_Emotion_Recognition_from_Speech

##  Project Overview
This repository hosts a production-grade Speech Emotion Recognition (SER) framework driven by a custom 1D Temporal Convolutional Neural Network (CNN) architecture. Sourced using the uncorrupted Toronto Emotional Speech Source (TESS) dataset, this engine isolates spatial-temporal auditory characteristics to classify human emotional cues into explicit biometric targets with institutional-grade accuracy.

By switching from legacy saving formats to a native Keras serialization workflow and utilizing targeted feature noise augmentation, the implementation prevents data leakage and ensures zero operational warnings during compilation or deployment.

---

##  Production Architecture & Core Features

### 1. Multi-Channel Acoustic Processing
Instead of processing flat audio tracks, raw waveforms are systematically ingested via `librosa` at a fixed sample rate of 22050Hz and mapped into a high-dimensional feature block across three specialized dimensions:
* **Channel 1 (Static Layer)**: 13 Mel-Frequency Cepstral Coefficients (MFCCs) tracking spectral boundaries.
* **Channel 2 (Velocity Layer)**: First-order delta coefficients tracking dynamic frequency trajectories.
* **Channel 3 (Acceleration Layer)**: Second-order delta-delta coefficients capturing rate-of-velocity transitions.

### 2. Leakage-Proof Data Hygiene
* **Augmentation Isolation**: Training data matrices undergo an out-of-sample Gaussian noise treatment framework (`apply_train_augmentation`) applied exclusively to the training subset. Validation and test folds remain pristine.
* **Structural Conformity**: Temporal columns are padded or truncated dynamically to a precise frame grid across 108 distinct time steps, guaranteeing predictable feature maps.

### 3. Regularized 1D Temporal CNN Topology
The deep learning compilation graph is heavily protected against over-memorization using strategic pooling and dropout distributions:
* **Spatial Dropout Layers**: Replaces standard cell dropouts with `SpatialDropout1D` blocks (0.4 and 0.5) to deactivate entire feature maps across sequential frames, neutralizing training-set noise memorization.
* **Stabilization Stack**: Alternating 1D Convolution layers (`Conv1D` filters ranging from 64 to 256) paired with `BatchNormalization` for optimized internal covariate alignment.

---

##  Audited Performance Logs & Validation Metrics

The deep learning paradigm achieved balanced classification indicators across all evaluated vocal profiles, logging an exceptional overall accuracy score:

* **Model Production Target Accuracy**: **98.59%**
* **Native Serialization Status**: Verified `.keras` compliance export with zero warnings.

### Core Classification Report
| Emotion Target | Precision | Recall | F1-Score | Evaluation Support |
| :--- | :--- | :--- | :--- | :--- |
| **Angry** | 1.00 | 1.00 | 1.00 | 160 |
| **Happy** | 1.00 | 1.00 | 1.00 | 160 |
| **Sad** | 0.95 | 1.00 | 0.97 | 160 |
| **Neutral** | 1.00 | 0.94 | 0.97 | 160 |

### Confirmed Confusion Matrix
* **Angry Cohort**: 160 correctly identified.
* **Happy Cohort**: 160 correctly identified.
* **Sad Cohort**: 160 correctly identified.
* **Neutral Cohort**: 151 correctly identified (9 misclassified as Sad).

---

## Repository Structure
```texts
CodeAlpha_Speech_Emotion_Recognition/
│
├── main.py                                  # Pipeline script: Feature engineering, CNN training, and metrics
├── TESS_Dataset.zip                         # Local raw compression archive
├── TESS_Acoustic_Data/                      # Extracted runtime diagnostic data directory
├── production_speech_emotion_1d_cnn.keras  # Serialized production-grade model asset
├── README.md                                # System verification documentation
└── .gitignore                               # Python runtime cache and environment exclusions
