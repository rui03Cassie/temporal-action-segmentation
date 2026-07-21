import os
import numpy as np
from collections import defaultdict, Counter

# ==========================================================
# Parameters
# ==========================================================

STACK_SIZE = 64         # 与I3D提取保持一致
STEP_SIZE = 1            # 修改这里即可

# ==========================================================
# Paths（保持不变）
# ==========================================================

org_npy_dir = '/home/users/ntu/lchen046/scratch/i3d_output_64/i3d'
org_label_dir = '/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/gtea/groundTruth'

video_path_list_txt = '/home/users/ntu/lchen046/video_features/video_paths.txt'

output_dir = '/home/users/ntu/lchen046/scratch/ms-tcn/data_padding_64/gtea/features'
os.makedirs(output_dir, exist_ok=True)


# ==========================================================
# label generation
# ==========================================================

def build_feature_labels(
    frame_labels,
    feature_num,
    stack_size,
    step_size,
    mode="center",
):
    """
    frame_labels : 原始逐帧label
    feature_num  : feature数量
    stack_size   : I3D stack size
    step_size    : 滑窗step
    mode:
        center
        majority
    """

    feature_labels = []

    n_frames = len(frame_labels)

    # 有多少真实窗口
    valid_windows = max(
        0,
        (n_frames - stack_size) // step_size + 1
    )

    for i in range(valid_windows):

        start = i * step_size

        if mode == "center":

            center = start + stack_size // 2

            if center >= n_frames:
                center = n_frames - 1

            feature_labels.append(
                frame_labels[center]
            )

        elif mode == "majority":

            end = min(start + stack_size, n_frames)

            window = frame_labels[start:end]

            feature_labels.append(
                Counter(window).most_common(1)[0][0]
            )

        else:
            raise ValueError("mode must be center or majority")

    # ------------------------------------------------------
    # step=1时与你的I3D代码一致
    # 尾部feature是复制最后一个feature
    # label也复制最后一个label
    # ------------------------------------------------------

    if step_size == 1:

        while len(feature_labels) < feature_num:

            feature_labels.append(
                feature_labels[-1]
            )

    # ------------------------------------------------------
    # 保险检查
    # ------------------------------------------------------

    if len(feature_labels) > feature_num:

        feature_labels = feature_labels[:feature_num]

    if len(feature_labels) != feature_num:

        raise RuntimeError(
            f"Generated {len(feature_labels)} labels "
            f"but feature number is {feature_num}"
        )

    return feature_labels


# ==========================================================
# Read video list
# ==========================================================

with open(video_path_list_txt) as f:
    file_paths = [
        line.strip()
        for line in f
        if line.strip().endswith(".mp4")
    ]

groups = defaultdict(dict)

for path in file_paths:

    basename = os.path.splitext(
        os.path.basename(path)
    )[0]

    groups[basename]["rgb"] = os.path.join(
        org_npy_dir,
        basename + "_rgb.npy"
    )

    groups[basename]["flow"] = os.path.join(
        org_npy_dir,
        basename + "_flow.npy"
    )

    groups[basename]["label"] = os.path.join(
        org_label_dir,
        basename + ".txt"
    )

# ==========================================================
# Process
# ==========================================================

for video_name, files in groups.items():

    print("=" * 60)
    print(video_name)

    rgb = np.load(files["rgb"])
    flow = np.load(files["flow"])

    assert rgb.shape[0] == flow.shape[0]

    feature = np.concatenate(
        [rgb, flow],
        axis=1
    )

    with open(files["label"], "r") as f:

        frame_labels = [
            line.strip()
            for line in f
            if line.strip()
        ]

    feature_labels = build_feature_labels(
        frame_labels=frame_labels,
        feature_num=feature.shape[0],
        stack_size=STACK_SIZE,
        step_size=STEP_SIZE,
        mode="center",          # 可改为 majority
    )

    # ------------------------------------------------------

    np.save(
        os.path.join(
            output_dir,
            video_name + ".npy"
        ),
        feature
    )

    with open(
        os.path.join(
            output_dir,
            video_name + ".txt"
        ),
        "w"
    ) as f:

        for lb in feature_labels:
            f.write(lb + "\n")

    print(
        f"feature : {feature.shape}"
    )

    print(
        f"labels  : {len(feature_labels)}"
    )

print("\nDone.")