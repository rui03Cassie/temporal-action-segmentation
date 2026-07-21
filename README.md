# Temporal Action Segmentation Framework

This repository contains the implementation used in my dissertation on **Temporal Action Segmentation (TAS)**.

The project consists of two major components:

- **Feature Extraction**
  - I3D
  - X3D
- **Temporal Segmentation**
  - MS-TCN

The repository provides the complete pipeline from video feature extraction to temporal action segmentation.

---

# Repository Structure

```
.
├── feature_extractors
│   ├── i3d
│   └── x3d
└── temporal_models
    └── mstcn
```

---

# Components

## I3D

Extract RGB and optical flow features from videos.

## X3D

Alternative feature extractor for efficiency experiments.

## MS-TCN

Temporal action segmentation network using extracted features.

---

# Overall Pipeline

```
Videos
   │
   ▼
Feature Extraction
(I3D / X3D)
   │
   ▼
Feature Post-processing
   │
   ▼
Processed Features
(.npy)
Ground Truth
(.txt)
   │
   ▼
MS-TCN
Training
   │
   ▼
Prediction
   │
   ▼
Evaluation
```

---

# Requirements

- Python 3.x
- PyTorch
- CUDA (optional)

Install additional dependencies according to your environment.

---

# Datasets

This repository does **not** include datasets or pretrained weights.

Please prepare your own datasets and configure the corresponding paths before running the code.

---

# Usage

Please refer to the README inside each module:

```
feature_extractors/i3d/README.md
feature_extractors/x3d/README.md
temporal_models/mstcn/README.md
```

---

# Notes

Before running the scripts, make sure to update all dataset paths and output paths according to your local environment.

---

# License

For research purposes only.