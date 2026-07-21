#!/usr/bin/env python3
'''
python /home/users/ntu/lchen046/scratch/ms-tcn/organize_mstcn_dataset.py \
    --src /home/users/ntu/lchen046/scratch/dataset/kk_padding_64 \
    --dst /home/users/ntu/lchen046/scratch/ms-tcn/data_padding_64_kk \
    --n_splits 4
'''
"""
将 I3D 生成的特征文件整理为 MS-TCN 所需的数据目录结构：

输出结构：
  <output_dir>/
  ├── features/          ← .npy 文件
  ├── groundTruth/       ← .txt 文件
  └── splits/
      ├── train.bundle   ← 训练集文件列表
      └── test.bundle    ← 测试集文件列表

用法：
  python organize_mstcn_dataset.py \
      --src  /path/to/dataset \
      --dst  /path/to/output \
      [--n_splits 4] \
      [--seed 42] \
      [--copy]           # 默认 move，加此参数改为 copy
"""

import os
import shutil
import argparse
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Organize I3D features into MS-TCN directory structure"
    )
    parser.add_argument(
        "--src", required=True,
        help="源文件夹路径（包含 .npy 和 .txt 文件）"
    )
    parser.add_argument(
        "--dst", required=True,
        help="目标根目录路径"
    )
    parser.add_argument(
        "--n_splits", type=int, default=4,
        help="交叉验证折数，默认 4（生成 split1~split4）"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="随机种子，保证 split 可复现，默认 42"
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="加此参数则复制文件（默认为移动）"
    )
    return parser.parse_args()


def collect_files(src: Path):
    """收集源目录下所有 .npy 和 .txt 文件（不递归子目录）"""
    npy_files = sorted(src.glob("*.npy"))
    txt_files = sorted(src.glob("*.txt"))
    return npy_files, txt_files


def make_dirs(dst: Path):
    """创建 MS-TCN 所需目录结构"""
    dirs = {
        "features":    dst / "features",
        "groundTruth": dst / "groundTruth",
        "splits":      dst / "splits",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def transfer_files(files, dest_dir: Path, use_copy: bool, label: str):
    """移动或复制文件到目标目录"""
    action = shutil.copy2 if use_copy else shutil.move
    verb = "复制" if use_copy else "移动"
    count = 0
    for f in files:
        dst_path = dest_dir / f.name
        action(str(f), str(dst_path))
        count += 1
    print(f"  [{label}] {verb}了 {count} 个文件 → {dest_dir}")
    return count


def generate_splits(npy_files, splits_dir: Path, n_splits: int, seed: int):
    """
    生成 K 折交叉验证 split，输出：
      train.split1.bundle … train.splitK.bundle
      test.split1.bundle  … test.splitK.bundle
    每个 split 中：test = 第 i 折，train = 其余所有折。
    """
    stems = [f.stem for f in npy_files]
    random.seed(seed)
    random.shuffle(stems)

    n = len(stems)
    # 尽量均匀切分成 K 折
    fold_size = n // n_splits
    remainder = n % n_splits

    folds = []
    idx = 0
    for i in range(n_splits):
        # 前 remainder 折各多分 1 个样本
        size = fold_size + (1 if i < remainder else 0)
        folds.append(stems[idx: idx + size])
        idx += size

    for i in range(n_splits):
        split_num = i + 1
        test_stems  = folds[i]
        train_stems = [s for j, fold in enumerate(folds) for s in fold if j != i]

        train_bundle = splits_dir / f"train.split{split_num}.bundle"
        test_bundle  = splits_dir / f"test.split{split_num}.bundle"

        train_bundle.write_text("\n".join(s + ".txt" for s in train_stems) + "\n", encoding="utf-8")
        test_bundle.write_text( "\n".join(s + ".txt" for s in test_stems)  + "\n", encoding="utf-8")

        print(f"  [split{split_num}] 训练: {len(train_stems)} 条 → {train_bundle.name}"
              f"  | 测试: {len(test_stems)} 条 → {test_bundle.name}")


def check_pairing(npy_files, txt_files):
    """检查 .npy 和 .txt 文件是否一一对应（按 stem）"""
    npy_stems = {f.stem for f in npy_files}
    txt_stems = {f.stem for f in txt_files}
    only_npy = npy_stems - txt_stems
    only_txt = txt_stems - npy_stems
    if only_npy:
        print(f"  ⚠️  有 .npy 但无对应 .txt：{sorted(only_npy)}")
    if only_txt:
        print(f"  ⚠️  有 .txt 但无对应 .npy：{sorted(only_txt)}")
    if not only_npy and not only_txt:
        print(f"   .npy 与 .txt 文件一一对应，共 {len(npy_stems)} 对")


def main():
    args = parse_args()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()

    if not src.exists():
        raise FileNotFoundError(f"源目录不存在：{src}")

    print(f"\n📂 源目录：{src}")
    print(f"📁 目标目录：{dst}\n")

    # 1. 收集文件
    npy_files, txt_files = collect_files(src)
    print(f"发现 {len(npy_files)} 个 .npy 文件，{len(txt_files)} 个 .txt 文件")

    if not npy_files and not txt_files:
        print("未在源目录找到任何 .npy 或 .txt 文件，请检查路径。")
        return

    # 2. 配对检查
    check_pairing(npy_files, txt_files)

    # 3. 创建目录
    dirs = make_dirs(dst)

    # 4. 转移文件
    print()
    transfer_files(npy_files, dirs["features"],    args.copy, ".npy → features")
    transfer_files(txt_files, dirs["groundTruth"], args.copy, ".txt → groundTruth")

    # 5. 生成 splits
    print()
    if npy_files:
        generate_splits(npy_files, dirs["splits"], args.n_splits, args.seed)
    else:
        print("  [splits] 没有 .npy 文件，跳过 split 生成。")

    print("\n 整理完成！目录结构：")
    print(f"  {dst}/")
    print(f"  ├── features/      ({len(npy_files)} 个 .npy)")
    print(f"  ├── groundTruth/   ({len(txt_files)} 个 .txt)")
    k = args.n_splits
    print(f"  └── splits/        (train.split1~{k}.bundle + test.split1~{k}.bundle)")


if __name__ == "__main__":
    main()