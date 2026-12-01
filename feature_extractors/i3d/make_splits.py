#!/usr/bin/env python3
"""
make_splits.py —— 生成 MS-TCN 的 splits/ 与 mapping.txt，I3D 与 X3D 共用同一份

用法:
    # 一次生成，同时写入多个数据目录（例如同一数据集的 I3D 与 X3D 目录）
    python make_splits.py --dataset desk --roots <i3d目录> <x3d目录>
    python make_splits.py --dataset gtea --roots <i3d目录> <x3d目录> --mapping_ref <原 gtea mapping.txt>
    python make_splits.py --dataset desk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/i3d_desk_80_sr_raw
    python make_splits.py --dataset desk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/x3d_desk_80_raw
    python make_splits.py --dataset desk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/x3d_desk_80
    python make_splits.py --dataset kk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/x3d_kk_80
    python make_splits.py --dataset gtea --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/x3d_gtea_80
    python make_splits.py --dataset kk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/i3d_kk_80
    python make_splits.py --dataset gtea --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/i3d_gtea_80_sr
    python make_splits.py --dataset desk --roots /home/users/ntu/lchen046/scratch/ms-tcn/prepared/x3d_desk_10


每个目录需包含 groundTruth/（prepare.py / align_features.py 的输出）。
脚本先检查各目录的 GT 文件名与内容完全一致，再只算一次划分与 mapping，写入每个目录:
    <root>/splits/train.splitK.bundle, test.splitK.bundle
    <root>/mapping.txt

划分方式（按 --dataset 选默认值）:
    gtea  按被试的标准 4 折：test.splitK = 名称以 "SK_" 开头的视频
    desk  按录像分组的多标签分层 K 折：名称 "录像名_NNN" 的片段属于同一录像，同一录像不跨 train/test
    kk    多标签分层 K 折，每个视频单独成组
    分层算法与原 make_splits 完全相同（MultilabelStratifiedKFold，shuffle=True，同一 seed 结果相同）。

mapping:
    默认为 GT 中出现的全部类别，按字母序编号。
    --mapping_ref 给出已有的 mapping.txt 时沿用其顺序与编号（例如 GTEA 原始 mapping），
    GT 中出现 ref 之外的类别会报错。
    GT 中出现 UNLABELED 会报错：不应引入原标注之外的类别。
"""
import argparse
import hashlib
import os
import re
import shutil
import sys
import time
from collections import defaultdict

import numpy as np

FORBIDDEN = {"UNLABELED"}
DEFAULT_GROUP_REGEX = {"desk": r"^(.*)_(\d{3})$", "kk": None, "gtea": None}
DEFAULT_MODE = {"desk": "stratified", "kk": "stratified", "gtea": "subject"}


def read_lines(p):
    with open(p, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_gt(roots):
    """读取第一个目录的 GT，并核对其余目录的文件名与内容完全一致"""
    ref = os.path.join(roots[0], "groundTruth")
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(ref) if f.endswith(".txt"))
    if not names:
        sys.exit(f"[ERROR] {ref} 中没有 .txt")
    for r in roots[1:]:
        d = os.path.join(r, "groundTruth")
        other = sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".txt"))
        if other != names:
            sys.exit(f"[ERROR] GT 文件名不一致: {ref} vs {d}\n"
                     f"        仅前者 {sorted(set(names) - set(other))[:5]}，仅后者 {sorted(set(other) - set(names))[:5]}")
        diff = [n for n in names if md5(f"{ref}/{n}.txt") != md5(f"{d}/{n}.txt")]
        if diff:
            sys.exit(f"[ERROR] {len(diff)} 个视频的 GT 内容不一致: {ref} vs {d}，例 {diff[:5]}")
    labels = [set(read_lines(f"{ref}/{n}.txt")) for n in names]
    return names, labels


def build_mapping(labels, mapping_ref):
    classes = sorted(set().union(*labels))
    bad = sorted(set(classes) & FORBIDDEN)
    if bad:
        sys.exit(f"[ERROR] GT 中出现 {bad}，不应引入原标注之外的类别。请先检查 prepare.py 的输出。")
    if not mapping_ref:
        return classes
    ref = []
    for line in read_lines(mapping_ref):
        idx, name = line.split(maxsplit=1)
        ref.append((int(idx), name))
    ref.sort()
    if [i for i, _ in ref] != list(range(len(ref))):
        sys.exit(f"[ERROR] {mapping_ref} 的编号不是 0..N-1 连续的")
    ref_names = [n for _, n in ref]
    extra = sorted(set(classes) - set(ref_names))
    if extra:
        sys.exit(f"[ERROR] GT 中有 mapping_ref 之外的类别: {extra}")
    unused = sorted(set(ref_names) - set(classes))
    if unused:
        print(f"[WARN] mapping_ref 中有 GT 未出现的类别（保留，不改编号）: {unused}")
    return ref_names


def splits_subject(names, num_folds):
    """GTEA 标准划分：第 K 折 test = 被试 SK"""
    subj = [n.split("_")[0] for n in names]
    found = sorted(set(subj))
    expect = [f"S{k}" for k in range(1, num_folds + 1)]
    if found != expect:
        sys.exit(f"[ERROR] 按被试划分需要被试恰好为 {expect}，实际为 {found}")
    out = []
    for k in range(1, num_folds + 1):
        test = [i for i, s in enumerate(subj) if s == f"S{k}"]
        train = [i for i, s in enumerate(subj) if s != f"S{k}"]
        out.append((train, test))
    return out, {n: s for n, s in zip(names, subj)}


def splits_stratified(names, labels, classes, num_folds, seed, group_regex):
    """与原 make_splits 相同：在组（录像）层面做多标签分层 K 折，再展开回视频"""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    group_re = re.compile(group_regex) if group_regex else None

    def group_of(name):
        m = group_re.match(name) if group_re else None
        return m.group(1) if m else name

    groups = defaultdict(list)
    for i, v in enumerate(names):
        groups[group_of(v)].append(i)
    group_names = sorted(groups, key=lambda g: groups[g][0])

    cls2idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(group_names), len(classes)), dtype=int)
    for gi, g in enumerate(group_names):
        for i in groups[g]:
            for lbl in labels[i]:
                Y[gi, cls2idx[lbl]] = 1
    print(f"{len(names)} 个视频，{len(group_names)} 个组（录像）")

    mskf = MultilabelStratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    out = []
    for train_g, test_g in mskf.split(np.zeros((len(group_names), 1)), Y):
        train = sorted(i for gi in train_g for i in groups[group_names[gi]])
        test = sorted(i for gi in test_g for i in groups[group_names[gi]])
        out.append((train, test))
    return out, {n: group_of(n) for n in names}


def check_splits(folds, names, group_of):
    seen = defaultdict(int)
    for k, (train, test) in enumerate(folds, 1):
        assert not set(train) & set(test), f"split{k}: 同一视频同时在 train 与 test"
        assert len(train) + len(test) == len(names), f"split{k}: 有视频遗漏"
        leak = {group_of[names[i]] for i in train} & {group_of[names[i]] for i in test}
        assert not leak, f"split{k} 存在录像泄漏: {sorted(leak)[:5]}"
        for i in test:
            seen[i] += 1
    assert all(seen[i] == 1 for i in range(len(names))), "有视频不是恰好出现在一个 test 中"


def write_outputs(root, folds, names, classes, overwrite):
    splits_dir = os.path.join(root, "splits")
    mapping = os.path.join(root, "mapping.txt")
    exists = (os.path.isdir(splits_dir) and os.listdir(splits_dir)) or os.path.exists(mapping)
    if exists:
        if not overwrite:
            sys.exit(f"[ERROR] {root} 已有 splits/ 或 mapping.txt；确认替换请加 --overwrite（旧文件会自动备份）")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = os.path.join(root, f"splits_mapping_backup_{stamp}")
        os.makedirs(bak)
        if os.path.isdir(splits_dir):
            shutil.move(splits_dir, os.path.join(bak, "splits"))
        if os.path.exists(mapping):
            shutil.move(mapping, os.path.join(bak, "mapping.txt"))
        print(f"  旧文件已备份到 {bak}")
    os.makedirs(splits_dir)
    with open(mapping, "w", encoding="utf-8") as f:
        for i, c in enumerate(classes):
            f.write(f"{i} {c}\n")
    for k, (train, test) in enumerate(folds, 1):
        for tag, idx in (("train", train), ("test", test)):
            with open(os.path.join(splits_dir, f"{tag}.split{k}.bundle"), "w", encoding="utf-8") as f:
                f.writelines(f"{names[i]}.txt\n" for i in idx)


def main():
    ap = argparse.ArgumentParser(description="生成 splits/ 与 mapping.txt（多个数据目录共用）")
    ap.add_argument("--dataset", required=True, choices=["gtea", "desk", "kk"])
    ap.add_argument("--roots", required=True, nargs="+", help="一个或多个数据目录（各含 groundTruth/）")
    ap.add_argument("--num_folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["stratified", "subject"], help="默认: gtea=subject，desk/kk=stratified")
    ap.add_argument("--group_regex", help="覆盖录像分组规则（默认: desk 为 '^(.*)_(\\d{3})$'，kk 不分组）")
    ap.add_argument("--mapping_ref", help="沿用已有 mapping.txt 的类别顺序与编号")
    ap.add_argument("--overwrite", action="store_true", help="替换已有 splits/ 与 mapping.txt（自动备份）")
    args = ap.parse_args()

    for r in args.roots:
        if not os.path.isdir(os.path.join(r, "groundTruth")):
            sys.exit(f"[ERROR] {r} 下没有 groundTruth/")
        has_old = (os.path.isdir(os.path.join(r, "splits")) and os.listdir(os.path.join(r, "splits"))) \
            or os.path.exists(os.path.join(r, "mapping.txt"))
        if has_old and not args.overwrite:
            sys.exit(f"[ERROR] {r} 已有 splits/ 或 mapping.txt；确认替换请加 --overwrite（旧文件会自动备份）")
    mode = args.mode or DEFAULT_MODE[args.dataset]
    regex = args.group_regex if args.group_regex is not None else DEFAULT_GROUP_REGEX[args.dataset]

    names, labels = load_gt(args.roots)
    if len(args.roots) > 1:
        print(f"{len(args.roots)} 个目录的 GT 完全一致（{len(names)} 个视频）")
    classes = build_mapping(labels, args.mapping_ref)
    print(f"mapping: {len(classes)} 类 {classes}")

    if mode == "subject":
        folds, group_of = splits_subject(names, args.num_folds)
    else:
        folds, group_of = splits_stratified(names, labels, classes, args.num_folds, args.seed, regex)
    check_splits(folds, names, group_of)

    for k, (train, test) in enumerate(folds, 1):
        n_groups = len({group_of[names[i]] for i in test})
        print(f"split{k}: train {len(train)} / test {len(test)} 个视频（test 含 {n_groups} 个组）")

    for r in args.roots:
        write_outputs(r, folds, names, classes, args.overwrite)
        print(f"写入 {r}/splits/ 与 {r}/mapping.txt")


if __name__ == "__main__":
    main()