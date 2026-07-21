#!/usr/bin/env python3
'''
python /home/users/ntu/lchen046/scratch/ms-tcn/generate_mapping.py \
    --gt_dir  /home/users/ntu/lchen046/scratch/ms-tcn/data_padding_32_kk/groundTruth \
    --out_dir /home/users/ntu/lchen046/scratch/ms-tcn/data_padding_32_kk \
    --bg_first
'''
"""
从 groundTruth 文件夹下的所有 .txt 文件中，
自动收集所有动作标签，生成 MS-TCN 所需的 mapping.txt。

用法：
  python generate_mapping.py \
      --gt_dir  /path/to/groundTruth \
      --out_dir /path/to/output        # mapping.txt 会保存在这里
      [--bg_first]                     # 加此参数将 UNLABELED/background 类排在第 0 位
"""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir",  required=True, help="groundTruth 文件夹路径")
    parser.add_argument("--out_dir", required=True, help="mapping.txt 输出目录")
    parser.add_argument("--bg_first", action="store_true",
                        help="将 UNLABELED / background 类强制排在索引 0")
    return parser.parse_args()


# 常见背景/未标注类名
BG_LABELS = {"unlabeled", "background", "bg", "none", "null", "silence"}


def main():
    args = parse_args()
    gt_dir  = Path(args.gt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not gt_dir.exists():
        raise FileNotFoundError(f"groundTruth 目录不存在：{gt_dir}")

    # 收集所有标签
    all_labels = set()
    txt_files = sorted(gt_dir.glob("*.txt"))
    if not txt_files:
        print(" 未找到任何 .txt 文件，请检查路径。")
        return

    for f in txt_files:
        lines = f.read_text(encoding="utf-8").splitlines()
        for line in lines:
            label = line.strip()
            if label:
                all_labels.add(label)

    print(f"共扫描 {len(txt_files)} 个文件，发现 {len(all_labels)} 个唯一标签：")
    for l in sorted(all_labels):
        print(f"  {l}")

    # 排序：背景类优先放 index 0，其余按字母排序
    if args.bg_first:
        bg = sorted([l for l in all_labels if l.lower() in BG_LABELS])
        fg = sorted([l for l in all_labels if l.lower() not in BG_LABELS])
        ordered = bg + fg
    else:
        ordered = sorted(all_labels)

    # 写出 mapping.txt
    mapping_path = out_dir / "mapping.txt"
    with open(mapping_path, "w", encoding="utf-8") as f:
        for idx, label in enumerate(ordered):
            f.write(f"{idx} {label}\n")

    print(f"\n mapping.txt 已生成：{mapping_path}")
    print("内容预览：")
    for idx, label in enumerate(ordered):
        print(f"  {idx} {label}")


if __name__ == "__main__":
    main()