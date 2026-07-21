# I3D Feature Extraction

This module extracts RGB and optical flow features for Temporal Action Segmentation.

---

# Workflow

```
Videos
   │
   ▼
I3D Feature Extraction
   │
   ▼
RGB / Flow Features
(.npy)
   │
   ▼
Feature Post-processing
   │
   ▼
Processed Features
(.npy)

Ground Truth
(.txt)
```

---

# Step 1. Feature Extraction

Run

```bash
bash extract.sh
```

Before running, modify the configuration file according to your experiment.

Typical parameters include:

- input video directory
- output directory
- stack size
- step size

The extracted outputs are

```
xxx_rgb.npy
xxx_flow.npy
xxx_fps.npy
xxx_timestamps.npy
```

---

# Step 2. Feature Post-processing

Choose the appropriate script according to your ground-truth format.

## Option A

Ground truth contains labels only.

```bash
python postprocessor.py
```

---

## Option B

Ground truth contains timestamps.

```bash
python np_long_file_postprocessor.py
```

---

Before running either script, update

- stack size
- step size
- video FPS
- input path
- output path

The outputs are

```
xxx.npy
xxx.txt
```

These files are used as the inputs of MS-TCN.

---

# Step 3. Prepare MS-TCN Dataset

Copy the generated files into

```
features/
groundTruth/
```

The dataset should also contain

```
mapping.txt
splits/
```

Example

```
dataset/
├── features
├── groundTruth
├── mapping.txt
└── splits
```

---

# Step 4. Train MS-TCN

Move to

```
temporal_models/mstcn
```

Run

```bash
bash mstcn.sh
```

---

# Step 5. Prediction

```bash
bash mstcn_predict.sh
```

---

# Step 6. Evaluation

```bash
bash mstcn_eval.sh
```

---

# Important Notes

Before training, prediction, or evaluation, update the dataset paths in

```
main.py
eval.py
```

according to your local environment.

Similarly, before feature extraction or post-processing, update all input/output paths and experiment settings in the corresponding scripts or configuration files.