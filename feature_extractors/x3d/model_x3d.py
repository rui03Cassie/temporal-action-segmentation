import os
import json  # [NEW] 保存窗口配置元数据
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torchvision.io import read_video
from torchvision.transforms import Compose, Lambda
from torchvision.transforms._transforms_video import (
    CenterCropVideo,
    NormalizeVideo,
)
from pytorchvideo.transforms import (
    ShortSideScale,
    UniformTemporalSubsample  # [UNUSED] 时间采样改为在 _preprocess_input 中用索引表实现
)
from pytorchvideo.models.x3d import create_x3d_head


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mean = [0.45, 0.45, 0.45]
std = [0.225, 0.225, 0.225]
frames_per_second = 30

# standard X3D transform params (side_size/crop_size/num_frames/sampling_rate)
# num_frames * sampling_rate = the raw temporal span (in original frames) that
# gets uniformly subsampled down to num_frames before being fed to the network.
# This matches the official X3D pretrained-model input distribution.
model_transform_params = {
    "x3d_xs": {
        "side_size": 182,
        "crop_size": 182,
        "num_frames": 4,
        "sampling_rate": 12,
    },
    "x3d_s": {
        "side_size": 182,
        "crop_size": 182,
        "num_frames": 13,
        "sampling_rate": 6,
    },
    "x3d_m": {
        "side_size": 256,
        "crop_size": 256,
        "num_frames": 16,
        "sampling_rate": 5,
    }
}


class X3DFeatureExtractor:
    """Pure feature extractor built on a frozen, pretrained X3D backbone.

    Analogous in role to the I3D feature extractor used upstream of MSTCN:
    for every original frame of the input video, produces a single feature
    vector (sliding window, stride=1) that can be fed directly into
    MSTCN as a per-frame feature sequence.

    Output feature dimension is fixed at 2048 (the standard X3D pooled
    feature dimension, i.e. the output of the head's pre_conv -> pool ->
    post_conv stack, *before* the dropout/classification projection).

    [NEW] Temporal window ("stack") options:
        stack      : 窗口覆盖的原始帧数 L。默认 = num_frames * sampling_rate（x3d_m 为 80）
        num_frames : 从窗口中均匀抽取、送入网络的帧数。默认 = 模型标准值（x3d_m 为 16）
        dense      : True 时令 num_frames = stack（即 sampling_rate = 1，窗口内每帧都用）
        align      : "causal" -> 第 t 个特征看 [t-L+1, t]（旧版行为）
                     "center" -> 第 t 个特征看 [t-L//2, t-L//2+L-1]（与对齐后的 I3D 一致）
        pad_mode   : "zero"      -> 越界帧用 0（归一化后）填充（旧版行为）
                     "replicate" -> 越界帧用首/尾帧复制
    全部取默认值时，输出与旧版逐帧一致。
    """

    FEATURE_DIM = 2048

    def __init__(self, model_name: str = "x3d_m", eval_batch_size: int = 16,
                 stack: int = None, num_frames: int = None, dense: bool = False,
                 align: str = "causal", pad_mode: str = "zero"):  # [CHANGED] 新增 5 个参数
        self.model_name = model_name
        self.eval_batch_size = eval_batch_size
        self.transform_params = model_transform_params[model_name]

        # ---- [NEW] 时间窗口配置 ----
        p = self.transform_params
        self.stack = int(stack) if stack is not None else p["num_frames"] * p["sampling_rate"]
        if dense:
            self.num_frames = self.stack
        else:
            self.num_frames = int(num_frames) if num_frames is not None else p["num_frames"]
        assert align in ("causal", "center"), f"unknown align: {align}"
        assert pad_mode in ("zero", "replicate"), f"unknown pad_mode: {pad_mode}"
        self.align = align
        self.pad_mode = pad_mode
        # 窗口内的帧偏移（相对窗口起点）。取整方式与 pytorchvideo 的
        # uniform_temporal_subsample 完全相同（linspace -> clamp -> long），
        # 保证默认配置下与旧版逐帧一致；dense 时即为 arange(stack)。
        self.offsets = torch.clamp(
            torch.linspace(0, self.stack - 1, self.num_frames), 0, self.stack - 1
        ).long()
        print(f"[X3D] window: stack={self.stack}, num_frames={self.num_frames}, "
              f"align={self.align}, pad_mode={self.pad_mode}")
        # ---- [NEW] end ----

        # Spatial-only transform, applied once to the whole video.
        # (Temporal subsampling is applied per-window, see _preprocess_input.)
        self.spatial_transform = Compose(
            [
                Lambda(lambda x: x / 255.0),
                NormalizeVideo(mean, std),
                ShortSideScale(size=self.transform_params["side_size"]),
                CenterCropVideo(
                    crop_size=(self.transform_params["crop_size"], self.transform_params["crop_size"])
                )
            ]
        )
        # [REMOVED] self.temporal_subsample = UniformTemporalSubsample(...)
        #           由 self.offsets 索引表替代

        model = torch.hub.load('facebookresearch/pytorchvideo:main', model_name, pretrained=True, head_activation=None)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        old_res_head = model.blocks[-1]

        # 直接复用预训练 head 中的 ProjectedPool（pre_conv/pre_norm/pre_act/
        # post_conv/post_norm/post_act 均为预训练权重），不引入任何新参数。
        # 只把其中固定 kernel 的 AvgPool3d 换成无参数的 AdaptiveAvgPool3d(1)
        # （见下方 _GlobalFeaturePool），保证时空维度完全收缩到 (1,1,1)，
        # 输出固定为 2048 维。head 的 dropout/proj/output_pool（分类部分）丢弃。
        proj_pool = old_res_head.pool
        assert proj_pool.post_conv.out_channels == self.FEATURE_DIM

        # dim_in = old_res_head.pool.pre_conv.in_channels
        # dim_inner = old_res_head.pool.pre_conv.out_channels
        # pool_kernel_size = old_res_head.pool.pool.kernel_size

        # # Build a standard X3D head just to get correctly-initialized
        # # pre_conv/post_conv projection layers (dim_out=2048). num_classes is
        # # a dummy value here: we only reuse the pre_conv/post_conv/norm/act
        # # layers (the feature-producing part) and discard the
        # # dropout/proj/output_pool (classification) part entirely, since
        # # we're extracting features, not classifying.
        # #
        # # NOTE: we do NOT reuse full_head.pool's internal AvgPool3d(kernel_size=
        # # pool_kernel_size, stride=1) as-is. That fixed kernel size is only
        # # guaranteed to collapse the spatiotemporal dims to (1,1,1) if the
        # # input clip matches the *exact* official X3D preprocessing pipeline.
        # # In our sliding-window setup this isn't always exactly true, and a
        # # mismatch silently leaves a non-1 residual dimension (e.g. size 4)
        # # that gets folded into the channel dim by flatten() -- which is
        # # exactly what produced the "8192 channels instead of 2048" error
        # # downstream in MSTCN. Using AdaptiveAvgPool3d(1) instead forces a
        # # full collapse to (1,1,1) regardless of the exact input clip shape,
        # # guaranteeing a deterministic 2048-dim output.
        # full_head = create_x3d_head(
        #     dim_in=dim_in,
        #     dim_inner=dim_inner,
        #     dim_out=self.FEATURE_DIM,
        #     num_classes=self.FEATURE_DIM,
        #     pool_kernel_size=pool_kernel_size
        # )
        # proj_pool = full_head.pool



        class _GlobalFeaturePool(nn.Module):
            """pre_conv -> pre_norm -> pre_act -> global avg pool -> post_conv -> post_norm -> post_act"""
            def __init__(self, proj_pool):
                super().__init__()
                self.pre_conv = proj_pool.pre_conv
                self.pre_norm = proj_pool.pre_norm
                self.pre_act = proj_pool.pre_act
                self.global_pool = nn.AdaptiveAvgPool3d(1) # has no trainable parameters
                self.post_conv = proj_pool.post_conv
                self.post_norm = proj_pool.post_norm
                self.post_act = proj_pool.post_act


            def forward(self, x):
                x = self.pre_conv(x)
                if self.pre_norm is not None:
                    x = self.pre_norm(x)
                if self.pre_act is not None:
                    x = self.pre_act(x)
                x = self.global_pool(x)
                x = self.post_conv(x)
                if self.post_norm is not None:
                    x = self.post_norm(x)
                if self.post_act is not None:
                    x = self.post_act(x)
                return x

        self.feature_pool = _GlobalFeaturePool(proj_pool)
        self.feature_pool.eval()
        for p in self.feature_pool.parameters():
            p.requires_grad = False

        self.network = nn.Sequential(*model.blocks[:-1])
        self.network.to(device)
        self.feature_pool.to(device)

        # ---- 验证：feature_pool 中没有新权重（验证完可删除）----
        # 1. 是否为同一个对象（True 说明只是引用，没有新建）
        print(self.feature_pool.pre_conv is model.blocks[-1].pool.pre_conv)    # True
        # 2. 是否共享同一块权重内存
        print(self.feature_pool.post_conv is model.blocks[-1].pool.post_conv)  # True
        # 3. 新模块中所有参数是否都来自预训练模型
        print(self.feature_pool.post_conv.weight.data_ptr() ==
              model.blocks[-1].pool.post_conv.weight.data_ptr())               # True
        pretrained_ids = {id(p) for p in model.parameters()}
        print(all(id(p) in pretrained_ids for p in self.feature_pool.parameters()))  # True

    def _get_windows(self, video, window_size, stride):
        # [UNUSED] 旧版构造窗口的方法，新版不再调用（保留以便对照）
        B, C, T, H, W = video.shape
        t_w, h_w, w_w = window_size
        t_s, h_s, w_s = stride

        n_t = (T - t_w) // t_s + 1
        n_h = (H - h_w) // h_s + 1
        n_w = (W - w_w) // w_s + 1

        new_shape = (B, C, n_t, n_h, n_w, t_w, h_w, w_w)
        new_strides = (
            video.stride(0),  # B
            video.stride(1),  # C
            video.stride(2) * t_s,  # T with stride
            video.stride(3) * h_s,  # H with stride
            video.stride(4) * w_s,  # W with stride
            video.stride(2),  # t inner
            video.stride(3),  # h inner
            video.stride(4),  # w inner
        )

        strided = video.as_strided(size=new_shape, stride=new_strides)
        return strided.squeeze().transpose(0, 1)  # (num_windows, C, num_frames, H, W)

    def _preprocess_input(self, vid_name):
        """[CHANGED] Returns (video, frame_idx, fps, num_orig_frames).

        video:     (C, T', H, W) 空间变换后的整段视频（zero 模式下首尾各补 stack 帧 0）
        frame_idx: (T, num_frames) 索引表，第 t 行 = 第 t 个特征要取的帧在 video 中的下标
        不再一次性构造所有窗口（旧版会实体化 T x C x num_frames x H x W 的大张量），
        而是在 extract() 中按 batch 用索引表取帧。
        """
        video, _, info = read_video(vid_name, pts_unit="sec")
        fps = info.get("video_fps", frames_per_second)

        video = video.permute((3, 0, 1, 2)).to(torch.float)  # (T,H,W,C) -> (C,T,H,W)
        video = self.spatial_transform(video)
        C, T, H, W = video.shape

        # 每个特征 t 的窗口起点
        t = torch.arange(T)
        if self.align == "causal":
            start = t - self.stack + 1          # 窗口 [t-L+1, t]
        else:
            start = t - self.stack // 2         # 窗口 [t-L//2, t-L//2+L-1]
        frame_idx = start[:, None] + self.offsets[None, :]   # (T, num_frames)，可能越界

        # 越界处理
        if self.pad_mode == "zero":
            pad = torch.zeros(C, self.stack, H, W, dtype=video.dtype)
            video = torch.cat([pad, video, pad], dim=1)   # 首尾各补 stack 帧，足以覆盖任何越界
            frame_idx = frame_idx + self.stack
        else:  # replicate
            frame_idx = frame_idx.clamp(0, T - 1)

        assert len(frame_idx) == T  # no. of windows == orig length of video
        return video, frame_idx, fps, T

    def extract(self, vid_name):
        """Extract per-frame features for a single video.

        Returns:
            feats: np.ndarray of shape (T, 2048)
            fps: float
            timestamps_ms: np.ndarray of shape (T,)
        """
        t_start = time.time()

        video, frame_idx, fps, num_orig_frames = self._preprocess_input(vid_name)  # [CHANGED]

        feats = []
        with torch.no_grad():
            for i in range(0, num_orig_frames, self.eval_batch_size):
                # [CHANGED] 按 batch 用索引表从整段视频中取帧
                b_idx = frame_idx[i:i + self.eval_batch_size]          # (b, num_frames)
                batch = video[:, b_idx].permute(1, 0, 2, 3, 4)          # (b, C, num_frames, H, W)
                batch = batch.contiguous().to(device)
                x = self.network(batch)
                x = self.feature_pool(x)
                x = x.flatten(1)  # (b, 2048)
                assert x.shape[1] == self.FEATURE_DIM, (
                    f"Expected {self.FEATURE_DIM}-dim features, got {x.shape[1]}. "
                    f"This means the spatiotemporal pooling did not fully collapse "
                    f"to (1,1,1) -- check crop_size/num_frames vs the model's "
                    f"expected input clip shape."
                )
                feats.append(x.detach().cpu().numpy())
        feats = np.concatenate(feats, axis=0)

        timestamps_ms = (np.arange(num_orig_frames, dtype=np.float64) / fps) * 1000.0

        elapsed = time.time() - t_start
        fps_extraction_speed = num_orig_frames / elapsed if elapsed > 0 else float("inf")
        print(
            f"[X3D] {os.path.basename(vid_name)}: "
            f"{num_orig_frames} frames -> features {feats.shape} "
            f"(stack={self.stack}, nf={self.num_frames}, {self.align}) "  # [CHANGED] 打印窗口配置
            f"in {elapsed:.2f}s ({fps_extraction_speed:.2f} frames/s)"
        )

        return feats, fps, timestamps_ms

    def save_features(self, vid_name, output_dir):
        """Extract features for vid_name and save them in the I3D-style
        output layout expected by the downstream MSTCN pipeline:
            xxx_rgb.npy           (T, 2048)
            xxx_fps.npy           scalar
            xxx_timestamps_ms.npy (T,)
            xxx_meta.json         [NEW] 窗口配置，后处理据此决定平移量
        (no xxx_flow.npy: X3D has no optical-flow stream)
        """
        os.makedirs(output_dir, exist_ok=True)
        feats, fps, timestamps_ms = self.extract(vid_name)

        stem = Path(vid_name).stem
        np.save(os.path.join(output_dir, f"{stem}_rgb.npy"), feats)
        np.save(os.path.join(output_dir, f"{stem}_fps.npy"), np.array(fps))
        np.save(os.path.join(output_dir, f"{stem}_timestamps_ms.npy"), timestamps_ms)

        # ---- [NEW] 元数据 ----
        # shift_to_center：后处理时需取第 t+shift 个特征才能让窗口以帧 t 为中心。
        # causal 时 = L-1-L//2（L=80 时为 39，即日志中的平移量）；center 时 = 0（不要再平移）。
        meta = {
            "model_name": self.model_name,
            "stack": self.stack,
            "num_frames": self.num_frames,
            "align": self.align,
            "pad_mode": self.pad_mode,
            "shift_to_center": (self.stack - 1 - self.stack // 2) if self.align == "causal" else 0,
        }
        with open(os.path.join(output_dir, f"{stem}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        # ---- [NEW] end ----

        return {
            "rgb": os.path.join(output_dir, f"{stem}_rgb.npy"),
            "fps": os.path.join(output_dir, f"{stem}_fps.npy"),
            "timestamps_ms": os.path.join(output_dir, f"{stem}_timestamps_ms.npy"),
            "meta": os.path.join(output_dir, f"{stem}_meta.json"),
        }