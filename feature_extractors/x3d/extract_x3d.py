"""
X3D feature extraction script, analogous to the I3D `extract.sh` workflow.

Usage:
    python extract.py --config x3d.yml

x3d.yml example:
    input_dir: /path/to/videos
    output_dir: /path/to/x3d_output
    model_name: x3d_m          # x3d_xs | x3d_s | x3d_m
    video_ext: mp4
    eval_batch_size: 16
    # [NEW] 时间窗口（全部省略 = 旧版行为：stack=80, num_frames=16, causal, zero）
    stack: 80                  # 窗口覆盖的原始帧数 L
    num_frames: 16             # 送入网络的帧数（dense: true 时忽略）
    dense: false               # true -> num_frames = stack（sampling rate = 1）
    align: center              # causal | center
    pad_mode: replicate        # zero | replicate

For each `<name>.<video_ext>` file found (non-recursively) under `input_dir`,
writes to `output_dir`:
    <name>_rgb.npy            (T, 2048) per-frame features
    <name>_fps.npy            scalar fps
    <name>_timestamps_ms.npy  (T,) per-frame timestamps in ms
    <name>_meta.json          [NEW] window config (stack / num_frames / align / pad_mode / shift_to_center)

(no <name>_flow.npy is produced: X3D has no optical-flow stream)
"""
import argparse
import time
from glob import glob
import os

import yaml

from model_x3d import X3DFeatureExtractor


def load_config(config_path):
    with open(config_path, "r") as fs:
        cfg = yaml.safe_load(fs)
    cfg.setdefault("model_name", "x3d_m")
    cfg.setdefault("video_ext", "mp4")
    cfg.setdefault("eval_batch_size", 16)
    # [NEW] 时间窗口参数，默认值等价于旧版
    cfg.setdefault("stack", None)
    cfg.setdefault("num_frames", None)
    cfg.setdefault("dense", False)
    cfg.setdefault("align", "causal")
    cfg.setdefault("pad_mode", "zero")
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="x3d.yml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    input_dir = cfg["input_dir"]
    output_dir = cfg["output_dir"]
    model_name = cfg["model_name"]
    video_ext = cfg["video_ext"]
    eval_batch_size = cfg["eval_batch_size"]

    os.makedirs(output_dir, exist_ok=True)

    video_paths = sorted(glob(os.path.join(input_dir, f"*.{video_ext}")))
    print(f"[X3D] Found {len(video_paths)} videos in {input_dir}")
    print(f"[X3D] Using model '{model_name}', writing output to {output_dir}")

    extractor = X3DFeatureExtractor(
        model_name=model_name,
        eval_batch_size=eval_batch_size,
        stack=cfg["stack"],            # [NEW]
        num_frames=cfg["num_frames"],  # [NEW]
        dense=cfg["dense"],            # [NEW]
        align=cfg["align"],            # [NEW]
        pad_mode=cfg["pad_mode"],      # [NEW]
    )

    run_start = time.time()
    for vid_path in video_paths:
        extractor.save_features(vid_path, output_dir)
    total_elapsed = time.time() - run_start

    print(
        f"[X3D] Done. Extracted {len(video_paths)} videos "
        f"in {total_elapsed:.2f}s (avg {total_elapsed / max(len(video_paths), 1):.2f}s/video)"
    )


if __name__ == "__main__":
    main()