#!/usr/bin/env python3
"""
prepare.py —— 合并光流 + 标签换算到帧网格（不做特征平移）

用法:
    python prepare.py --dataset desk --backbone i3d
    python prepare.py --dataset kk   --backbone x3d --feat_dir /path/x3d_output_kk_48 --out_dir /path/out
    python prepare.py --dataset gtea --backbone x3d --limit 3          # 先试 3 个视频
    python prepare.py --dataset kk --backbone i3d 
    python prepare.py --dataset gtea --backbone i3d 
    python prepare.py --dataset desk --backbone x3d
    python prepare.py --dataset desk --backbone i3d



做的事:
  特征  I3D: <name>_rgb.npy 与 <name>_flow.npy 按通道拼接 (T, 2048)，顺序不变
        X3D: <name>_rgb.npy 原样复制，顺序不变
  GT    只取决于数据集，与 backbone 无关:
        gtea  原始 GT 每帧一行，逐帧复制
        desk  原始 GT 为 10 fps 每行一个标签，每个重复 3 次到 30 fps 视频帧
        kk    标注 "ss:ff ss:ff label"，ff 为 30 fps 帧号（从 0 开始，结束帧包含在内），
              换算为秒后映射到视频帧（fps 读 <name>_fps.npy）
        GT 长度一律对齐到特征帧数 T：短了用最后一个标签补齐，长了截断

输出:
  <out_dir>/features/<name>.npy
  <out_dir>/groundTruth/<name>.txt
  <out_dir>/report.csv           每个视频的状态、帧数、补齐/截断帧数等

注意: 这里输出的特征【未对齐】。训练主实验前需再跑 align_features.py。
"""
import argparse
import csv
import os
import sys

import numpy as np

# =====================================================================
# 路径配置：每个 (数据集, backbone) 单独写全，不做任何拼接或推断。
# 命令行的 --feat_dir / --label_dir / --video_list / --out_dir 可临时覆盖。
# 值为 None 表示尚未填写，运行时会报错提示。
# =====================================================================
HOME = "/home/users/ntu/lchen046"

PATHS = {
    # ---------------- Desktop Assembly ----------------
    ("desk", "i3d"): dict(
        feat_dir=f"{HOME}/scratch/desk/i3d_output_80_sr/i3d", 
        # feat_dir=f"{HOME}/scratch/desk/i3d_output_80_desk/i3d", # /home/users/ntu/lchen046/scratch/desk/i3d_output_80_desk
        label_dir=f"{HOME}/scratch/dataset/desk_videos",
        # label_dir=f"{HOME}/x3d_try/dataset/fixed_order",
        video_list=f"{HOME}/video_features/video_paths_desk.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/i3d_desk_80_sr",
    ),
    ("desk", "x3d"): dict(
        feat_dir=f"{HOME}/scratch/x3d_output_desk_80_raw",
        label_dir=f"{HOME}/scratch/dataset/desk_videos",
        # label_dir=f"{HOME}/x3d_try/dataset/fixed_order",
        video_list=f"{HOME}/video_features/video_paths_desk.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/x3d_desk_80_raw",
    ),
    # ---------------- GTEA ----------------
    ("gtea", "i3d"): dict(
        feat_dir=f"{HOME}/scratch/gtea/i3d_output_56/i3d",   # GTEA 的 I3D 特征目录
        label_dir=f"{HOME}/scratch/TimestampActionSeg/data/gtea/groundTruth",
        video_list=f"{HOME}/video_features/video_paths_gtea.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/i3d_gtea_56",
    ),
    ("gtea", "x3d"): dict(
        feat_dir=f"{HOME}/scratch/x3d_output_gtea_80_sr",
        label_dir=f"{HOME}/scratch/TimestampActionSeg/data/gtea/groundTruth",
        video_list=f"{HOME}/video_features/video_paths_gtea.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/x3d_gtea_80_sr",
    ),
    # ---------------- KK ----------------
    ("kk", "i3d"): dict(
        feat_dir=f"{HOME}/scratch/kk/i3d_output_80/i3d",
        label_dir=f"{HOME}/x3d_try/dataset/kk_assembly/raw",
        video_list=f"{HOME}/video_features/video_paths_kk.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/i3d_kk_80",
    ),
    ("kk", "x3d"): dict(
        feat_dir=f"{HOME}/scratch/x3d_output_kk_80_sr",
        label_dir=f"{HOME}/x3d_try/dataset/kk_assembly/raw",
        video_list=f"{HOME}/video_features/video_paths_kk.txt",
        out_dir=f"{HOME}/scratch/ms-tcn/prepared/x3d_kk_80_sr",
    ),
}

# =====================================================================
# 数据集相关常量
# =====================================================================
DESK_LABEL_REPEAT = 3        # Desk: 30 fps 视频 / 10 fps 标签

KK_SUB_UNIT = 30             # KK 标注 ss:ff 中 ff 为 30 fps 帧号
KK_LABEL_EXCEED_TOL = 0.2    # 秒；标注结束时刻超出视频时长多于此值则跳过该视频
KK_EXCLUDE = {               # 标注确认有误的视频
    "20250515_20250515155551_20250515155559_155551",   # 标注与 160341 完全相同（复制）
    "20250515_20250515155315_20250515155322_155315",   # 标注比视频长 2.6 s，疑似 155254 的重复标注
}
KK_ALLOW_EXCEED = set()      # 人工核对后放行的视频（超出视频结尾的标注部分被丢弃），
                             # 例如 {"20250515_20250515161834_20250515161841_161834"}
# 不引入原标注之外的类别（不写 UNLABELED）：
#   视频结尾没被标注覆盖的帧 → 用最后一个标签补齐（与 Desk / GTEA 的规则相同，计入 n_pad）
#   开头或中间有未覆盖的帧   → 该视频跳过，状态 unlabeled_gap（报告给出帧数）


class SkipVideo(Exception):
    """该视频按规则跳过（不是程序错误），原因写进报告。"""

    def __init__(self, status, **info):
        super().__init__(status)
        self.status = status
        self.info = info


# =====================================================================
# 通用工具
# =====================================================================
def read_nonempty_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def read_video_names(video_list):
    with open(video_list) as f:
        return [os.path.splitext(os.path.basename(l.strip()))[0]
                for l in f if l.strip().endswith(".mp4")]


def require_file(path):
    if not os.path.exists(path):
        raise SkipVideo("missing_file", missing=path)
    return path


def fit_length(labels, n_frames):
    """短了用最后一个标签补齐，长了截断。返回 (labels, 补齐帧数, 截断帧数)。"""
    labels = list(labels)
    n_pad = max(0, n_frames - len(labels))
    n_trunc = max(0, len(labels) - n_frames)
    if n_pad:
        labels += [labels[-1]] * n_pad
    return labels[:n_frames], n_pad, n_trunc


# =====================================================================
# 特征
# =====================================================================
def load_features(backbone, feat_dir, name):
    rgb = np.load(require_file(os.path.join(feat_dir, f"{name}_rgb.npy")))
    if backbone == "x3d":
        return rgb
    flow = np.load(require_file(os.path.join(feat_dir, f"{name}_flow.npy")))
    if rgb.shape[0] != flow.shape[0]:
        raise SkipVideo("rgb_flow_length_mismatch", n_rgb=rgb.shape[0], n_flow=flow.shape[0])
    return np.concatenate([rgb, flow], axis=1)


def load_fps(feat_dir, name):
    path = os.path.join(feat_dir, f"{name}_fps.npy")
    if not os.path.exists(path):
        sys.exit(f"[ERROR] 找不到 {path}\n"
                 f"        KK 需要从特征目录读取 <name>_fps.npy，请确认该目录是否保存了 fps 文件。")
    return float(np.load(path))


# =====================================================================
# GT：三个数据集各一个函数，输入 (视频名, 帧数 T)，输出逐帧标签与报告信息
# =====================================================================
def gt_gtea(label_dir, feat_dir, name, n_frames):
    raw = read_nonempty_lines(require_file(os.path.join(label_dir, f"{name}.txt")))
    labels, n_pad, n_trunc = fit_length(raw, n_frames)
    return labels, dict(n_raw_labels=len(raw), n_label_frames=len(raw),
                        n_pad=n_pad, n_trunc=n_trunc)


def gt_desk(label_dir, feat_dir, name, n_frames):
    raw = read_nonempty_lines(require_file(os.path.join(label_dir, f"{name}.txt")))
    expanded = np.repeat(raw, DESK_LABEL_REPEAT).tolist()
    labels, n_pad, n_trunc = fit_length(expanded, n_frames)
    return labels, dict(n_raw_labels=len(raw), n_label_frames=len(expanded),
                        n_pad=n_pad, n_trunc=n_trunc)


def kk_ts_to_sec(ts):
    """'ss:ff' 或 'mm:ss:ff'，ff 为 30 fps 帧号"""
    *mm, ss, ff = map(int, ts.split(":"))
    return (mm[0] * 60 if mm else 0) + ss + ff / KK_SUB_UNIT


def kk_load_segments(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if len(toks) < 3:
                continue
            lab = " ".join(toks[2:]).strip("“”\"'")
            s = kk_ts_to_sec(toks[0])
            e = kk_ts_to_sec(toks[1]) + 1.0 / KK_SUB_UNIT   # 结束帧包含在内
            if e <= s:
                print(f"  [WARN] {os.path.basename(path)}: 结束早于开始，已跳过: {line.strip()}")
                continue
            segs.append((s, e, lab))
    return sorted(segs)


def gt_kk(label_dir, feat_dir, name, n_frames):
    if name in KK_EXCLUDE:
        raise SkipVideo("excluded")
    fps = load_fps(feat_dir, name)
    segs = kk_load_segments(require_file(os.path.join(label_dir, f"{name}.txt")))
    if not segs:
        raise SkipVideo("empty_label")
    duration = n_frames / fps
    label_end = max(e for _, e, _ in segs) - 1.0 / KK_SUB_UNIT
    info = dict(fps=fps, duration=round(duration, 3), label_end=round(label_end, 3))
    if label_end > duration + KK_LABEL_EXCEED_TOL and name not in KK_ALLOW_EXCEED:
        raise SkipVideo("label_exceeds_video", **info)

    t = np.arange(n_frames) / fps
    labels = np.full(n_frames, None, dtype=object)
    for s, e, lab in segs:
        labels[(t >= s) & (t < e)] = lab
    covered = np.array([l is not None for l in labels])
    if not covered.any():
        raise SkipVideo("empty_label", **info)
    last = int(np.flatnonzero(covered)[-1])
    n_gap = int((~covered[:last + 1]).sum())
    if n_gap:
        raise SkipVideo("unlabeled_gap", unlabeled_frames=n_gap, **info)
    n_pad = n_frames - 1 - last
    labels[last + 1:] = labels[last]
    # 标注超出视频结尾、被丢弃的帧数（仅 KK_ALLOW_EXCEED 或在容差内时 > 0）
    n_trunc = max(0, int(np.ceil((label_end + 1.0 / KK_SUB_UNIT - duration) * fps - 1e-6)))
    info.update(n_pad=n_pad, n_trunc=n_trunc, unlabeled_frames=0)
    return labels.tolist(), info


GT_FUNCS = {"gtea": gt_gtea, "desk": gt_desk, "kk": gt_kk}


# =====================================================================
# 主流程
# =====================================================================
def resolve_paths(args):
    cfg = dict(PATHS[(args.dataset, args.backbone)])
    for k in ("feat_dir", "label_dir", "video_list", "out_dir"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
        if not cfg[k]:
            sys.exit(f"[ERROR] PATHS[({args.dataset!r}, {args.backbone!r})]['{k}'] 未填写，"
                     f"请在 prepare.py 顶部填写，或用 --{k} 指定。")
    for k in ("feat_dir", "label_dir", "video_list"):
        if not os.path.exists(cfg[k]):
            sys.exit(f"[ERROR] {k} 不存在: {cfg[k]}")
    return cfg


def check_out_dir(out_dir, overwrite):
    feat_out = os.path.join(out_dir, "features")
    gt_out = os.path.join(out_dir, "groundTruth")
    existing = [d for d in (feat_out, gt_out) if os.path.isdir(d) and os.listdir(d)]
    if existing and not overwrite:
        sys.exit(f"[ERROR] 输出目录非空: {existing}\n        确认要覆盖请加 --overwrite。")
    os.makedirs(feat_out, exist_ok=True)
    os.makedirs(gt_out, exist_ok=True)
    return feat_out, gt_out


def main():
    ap = argparse.ArgumentParser(description="合并光流 + 标签换算到帧网格（不做特征平移）")
    ap.add_argument("--dataset", required=True, choices=["gtea", "desk", "kk"])
    ap.add_argument("--backbone", required=True, choices=["i3d", "x3d"])
    ap.add_argument("--feat_dir", help="覆盖 PATHS 中的特征目录")
    ap.add_argument("--label_dir", help="覆盖 PATHS 中的原始标签目录")
    ap.add_argument("--video_list", help="覆盖 PATHS 中的视频列表")
    ap.add_argument("--out_dir", help="覆盖 PATHS 中的输出目录")
    ap.add_argument("--overwrite", action="store_true", help="允许写入非空输出目录")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个视频（调试用）")
    args = ap.parse_args()

    cfg = resolve_paths(args)
    feat_out, gt_out = check_out_dir(cfg["out_dir"], args.overwrite)
    names = read_video_names(cfg["video_list"])
    if args.limit:
        names = names[:args.limit]

    print(f"dataset={args.dataset}  backbone={args.backbone}  视频数={len(names)}")
    for k, v in cfg.items():
        print(f"  {k:10s} {v}")

    gt_func = GT_FUNCS[args.dataset]
    report = []
    for name in names:
        row = {"video": name, "status": "ok"}
        try:
            feat = load_features(args.backbone, cfg["feat_dir"], name)
            n = feat.shape[0]
            row.update(n_frames=n, feat_dim=feat.shape[1])
            labels, info = gt_func(cfg["label_dir"], cfg["feat_dir"], name, n)
            row.update(info)
            assert len(labels) == n, f"{name}: GT={len(labels)} 特征={n}"
            np.save(os.path.join(feat_out, f"{name}.npy"), feat)
            with open(os.path.join(gt_out, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(labels) + "\n")
        except SkipVideo as e:
            row["status"] = e.status
            row.update(e.info)
        report.append(row)

    # ---------- 报告 ----------
    keys = ["video", "status", "n_frames", "feat_dim", "fps", "duration", "label_end",
            "n_raw_labels", "n_label_frames", "n_pad", "n_trunc", "unlabeled_frames", "missing"]
    report_path = os.path.join(cfg["out_dir"], "report.csv")
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in report:
            w.writerow({k: r.get(k, "") for k in keys})

    # ---------- 汇总 ----------
    ok = [r for r in report if r["status"] == "ok"]
    print(f"\n共 {len(report)} 个视频，写出 {len(ok)} 个")
    from collections import Counter
    for st, c in Counter(r["status"] for r in report).items():
        print(f"  {st}: {c}")
    for r in report:
        if r["status"] != "ok":
            detail = {k: r[k] for k in ("missing", "duration", "label_end", "n_rgb", "n_flow", "unlabeled_frames") if k in r}
            print(f"    {r['status']:24s} {r['video']} {detail}")

    if ok and "n_pad" in ok[0]:
        pads = [r["n_pad"] for r in ok]
        truncs = [r["n_trunc"] for r in ok]
        print(f"GT 长度对齐: 补齐的视频 {sum(p > 0 for p in pads)} 个（最多 {max(pads)} 帧），"
              f"截断的视频 {sum(t > 0 for t in truncs)} 个（最多 {max(truncs)} 帧）")
    if ok:
        classes = sorted({l for r in ok for l in read_nonempty_lines(os.path.join(gt_out, f"{r['video']}.txt"))})
        print(f"GT 中的类别 ({len(classes)}): {classes}")

    # 输出目录里残留的、本次没写的文件（例如覆盖旧目录时）
    written = {r["video"] for r in ok}
    stale = sorted({os.path.splitext(f)[0] for d in (feat_out, gt_out) for f in os.listdir(d)} - written)
    if stale:
        print(f"[WARN] 输出目录中有 {len(stale)} 个本次未写出的旧文件（如 {stale[:3]}），请确认是否需要删除。")

    print(f"报告: {report_path}")
    print("提示: 本输出的特征未对齐，训练主实验前请运行 align_features.py。")


if __name__ == "__main__":
    main()