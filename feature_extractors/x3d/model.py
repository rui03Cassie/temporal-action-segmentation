import os
import pickle
import numpy as np
from sklearn.utils import compute_class_weight
import torch
import torch.cuda
import torch.nn as nn
import torch.optim
import torch.utils
import torch.utils.data
import torch.nn.functional as F

from tqdm import tqdm

from sklearn.model_selection import train_test_split

from torchvision.io import read_video
from torchvision.transforms import Compose, Lambda
from torchvision.transforms._transforms_video import (
    CenterCropVideo,
    NormalizeVideo,
)
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    ShortSideScale,
    UniformTemporalSubsample
)
from pytorchvideo.models.x3d import create_x3d_head


device = torch.device( "cuda" if torch.cuda.is_available else "cpu" )

mean = [0.45, 0.45, 0.45]
std = [0.225, 0.225, 0.225]
frames_per_second = 30
model_transform_params  = {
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


class EarlyStopping:
    """From 
    - https://www.geeksforgeeks.org/deep-learning/how-to-handle-overfitting-in-pytorch-models-using-early-stopping/
    - https://stackoverflow.com/questions/71998978/early-stopping-in-pytorch
    """
    def __init__(self, patience:int=8, min_delta:float=0, direction="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.direction = direction
        self.early_stop = False
        self.counter = 0
        self.min_validation_loss = float('inf')
        self.best_model_state = None
        self.best_epoch = None

    def step(self, validation_loss, epoch, model):
        validation_loss = -validation_loss if self.direction == "max" \
                          else validation_loss

        if validation_loss <= self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
            self.best_epoch = epoch
            self.best_model_state = {k: v.cpu() for k, v in model.state_dict().items()} # TODO: Will be a problem for larger models since this will be stored in device
            
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def get_best_score(self):
        return -self.min_validation_loss if self.direction == "max" \
               else self.min_validation_loss

    def load_best_model(self, model):
        model.load_state_dict({k: v.to(device) for k, v in self.best_model_state.items()})


class X3D:

    def __init__(self,
                 num_classes,
                 model_name:str='x3d_m'):
        self.num_classes = num_classes
        self.model_name = model_name

        # Get transform parameters based on model
        self.transform_params = model_transform_params[model_name]

        # Note that this transform is specific to the slow_R50 model.
        self.transform = Compose(
            [
                # UniformTemporalSubsample(transform_params["num_frames"]),
                Lambda(lambda x: x/255.0),
                NormalizeVideo(mean, std),
                ShortSideScale(size=self.transform_params["side_size"]),
                CenterCropVideo(
                    crop_size=(self.transform_params["crop_size"], self.transform_params["crop_size"])
                )
            ]
        )

        model = torch.hub.load('facebookresearch/pytorchvideo:main', model_name, pretrained=True, head_activation=None)
        
        # freeze feature extraction layers
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        old_res_head = model.blocks[-1]
        dim_in = old_res_head.pool.pre_conv.in_channels
        dim_inner = old_res_head.pool.pre_conv.out_channels
        pool_kernel_size = old_res_head.pool.pool.kernel_size
        self.res_head = create_x3d_head(
            dim_in=dim_in,
            dim_inner=dim_inner,
            dim_out=(dim_inner+num_classes)//2,
            num_classes=num_classes,
            pool_kernel_size=pool_kernel_size
        )

        self.network = nn.Sequential(
                            *model.blocks[:-1],
                            self.res_head
                       )
        self.network.to(device)

        # create new res head classification layer
        # res_head = model.blocks[-1]
        # num_feats = res_head.pool.post_conv.out_channels
        # cls_head = nn.Linear(num_feats, num_classes)
        # # allow head to be retrained
        # for p in cls_head.parameters():
        #     p.requires_grad = True
        # res_head.proj = cls_head

        # self.res_head = res_head
        # self.cls_head = cls_head

        # # final model
        # self.network = model
        # self.network.to(device)


    def _get_windows(self, video, window_size, stride):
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

        strided =  video.as_strided(size=new_shape, stride=new_strides)
        return strided.squeeze().transpose(0,1) # return as (num_windows, C, num_frames, H, W)


    # def _preprocess_input(self, vid_name):
    #     video = read_video(vid_name, pts_unit ="sec")[0].permute((3,0,1,2))
    #     # video = video.permute((3,0,1,2)) # (T,H,W,C) -> (C,T,H,W)

    #     video = self.transform(video)

    #     # split to clips each lasting model's input frames
    #     num_frames = self.transform_params["num_frames"]

    #     # pad video on start for causal prediction
    #     pad_length = num_frames-1
    #     C,T,H,W = video.shape
    #     padding = torch.zeros(C,pad_length,H,W)
    #     video = torch.cat([ padding, video ], dim=1)

    #     # out = []
    #     # for frame_idx in range(num_frames-1, video.shape[1]):
    #     #     w_end_idx = frame_idx + 1 # frame to predict is the last frame in window for causal prediction
    #     #     w_start_idx = w_end_idx - num_frames 
    #     #     window = video[ :, w_start_idx:w_end_idx ]
    #     #     out.append(window)

    #     # assert len(out) == T # no. of windows == orig length of video
    #     # out = torch.stack(out, dim=0)

    #     out = self._get_windows(
    #         video.unsqueeze(0), (num_frames, H, W), (1, H, W))
    #     assert len(out) == T # no. of windows == orig length of video
    #     return out
    def _preprocess_input(self, vid_name):
        video = read_video(vid_name, pts_unit ="sec")[0]
        print(f"Raw video shape (T,H,W,C): {video.shape}")
        
        # (T,H,W,C) -> (C,T,H,W)
        video = video.permute((3,0,1,2))
        print(f"After permute (C,T,H,W): {video.shape}")
        
        video = self.transform(video)
        print(f"After transform (C,T,H,W): {video.shape}")
        
        # 保存原始长度
        C, T_orig, H, W = video.shape
        print(f"Original video length: {T_orig}")
        
        # pad video on start for causal prediction
        num_frames = self.transform_params["num_frames"]
        pad_length = num_frames - 1
        print(f"Padding length: {pad_length}")
        
        padding = torch.zeros(C, pad_length, H, W, device=video.device)
        video = torch.cat([padding, video], dim=1)
        print(f"After padding length: {video.shape[1]}")
        
        # 使用_get_windows生成窗口
        out = self._get_windows(
            video.unsqueeze(0), 
            (num_frames, H, W),
            (1, H, W)
        )
        
        print(f"Number of windows generated: {len(out)}")
        print(f"Expected windows (T_orig): {T_orig}")
        
        return out

    def _get_cls_weights(self, Y):
        Y = np.concatenate(Y, axis=0)
        
        # 只对存在的类别计算权重
        present_classes = np.unique(Y) # to fit "compute_class_weight" 's rule
        Y_cls_wts = compute_class_weight(class_weight="balanced", 
                                    classes=present_classes, 
                                    y=Y)
        # 初始化所有类权重为 1.0（缺失的类默认权重=1.0）
        full_weights = np.ones(self.num_classes, dtype=np.float32)

        # 填充到对应位置
        for cls,w in zip(present_classes,Y_cls_wts):
            full_weights[cls] = w
        
        print("Unique labels in this fold:", np.unique(Y))  # 调试代码
        print("Class weights shape:", Y_cls_wts.shape) # 调试代码


        return torch.tensor(full_weights, dtype=torch.float)


    def calc_loss(self, Y_pred, Y, Y_cls_wts):
        # print(f"[Debug]Y_pred shape: {Y_pred.shape}")
        # print(f"[Debug]Y shape: {Y.shape}")
        # print(f"[Debug]Y_pred batch_size: {Y_pred.size(0)}")
        # print(f"[Debug]Y batch_size: {Y.size(0)}")
        # 确保权重张量长度和模型输出类别数相等。不足，补1；超出，截断
        num_classes = Y_pred.shape[1]  # 模型输出的类别数
        if Y_cls_wts is not None:
            if Y_cls_wts.shape[0] != num_classes:
                # 对齐权重长度
                full_weights = torch.ones(num_classes, device=Y_pred.device, dtype=torch.float)
                min_len = min(num_classes, Y_cls_wts.shape[0])
                full_weights[:min_len] = Y_cls_wts[:min_len].to(Y_pred.device)
                Y_cls_wts = full_weights
                
        return F.cross_entropy(Y_pred, Y, weight=Y_cls_wts)
    

    def calc_val_loss(self, Y_pred_logits, Y):
        """Calculate accuracy as validation loss"""
        assert len(Y_pred_logits) == len(Y)
        Y_pred = torch.argmax(Y_pred_logits, -1)
        num_total = len(Y)
        num_correct = torch.sum(Y_pred == Y)
        return num_correct / num_total


    def train(self, X, Y, num_epochs, bz, lr, decay=0.00005):
        print("=== 开始数据诊断 ===")
    
        # 1. 先检查原始数据
        for i in range(min(3, len(X))):
            print(f"\n样本 {i}:")
            
            # 读取原始视频信息
            video_data = read_video(X[i], pts_unit="sec")
            video_frames = video_data[0].shape[0]
            labels_count = len(Y[i])
            
            print(f"  原始视频帧数: {video_frames}")
            print(f"  标签数量: {labels_count}")
            print(f"  原始差值: {video_frames - labels_count}")
            
            # 2. 预处理并检查
            print(f"  预处理检查:")
            processed_X = self._preprocess_input(X[i])  # 这会打印调试信息
            print(f"  预处理后X长度: {len(processed_X)}")
            print(f"  最终差值(X-Y): {len(processed_X) - labels_count}")

        # load dataset
        Y_cls_wts = self._get_cls_weights(Y).to(device)
        print("Y_cls_wts:",Y_cls_wts) # 调试代码
        X = [ self._preprocess_input(el).to(torch.float) for el in tqdm(X) ]
        Y = [ torch.tensor(el, dtype=torch.long) for el in Y ]

        # stack dataset
        # NOTE DO NOT CALL. t
        # orch.cat() creates a COPY of the underlying data instead 
        # of just creating views. It blows up memory consumption 
        # X,Y = torch.cat(X, dim=0), torch.cat(Y, dim=0)

        train_X, val_X, train_Y, val_Y = train_test_split(
            X, Y, train_size=0.8, shuffle=True)
        # print('[Debug] len(train_X) = ',len(train_X[vid_idx]))
        # print('[Debug] len(train_Y) = ',len(train_Y[vid_idx]))
        # Create a mapping of sample_idx to location in the dataset
        train_window_sample_idxs = []
        # for vid_idx in range(len(train_X)):
        #     for window_idx in range(len(train_X[vid_idx])):
        #         train_window_sample_idxs.append((vid_idx, window_idx))
        for vid_idx in range(len(train_X)):
            # print('**',vid_idx)
            max_win = min(len(train_X[vid_idx]), len(train_Y[vid_idx]))
            # print(f'[Debug] len(train_X[{vid_idx}]) = {len(train_X[vid_idx])}')
            # print(f'[Debug] len(train_Y[{vid_idx}]) = {len(train_Y[vid_idx])}')
            for window_idx in range(max_win):
                train_window_sample_idxs.append((vid_idx, window_idx))
        train_window_sample_idxs = torch.tensor(train_window_sample_idxs, dtype=torch.long)
        train_num_samples = len(train_window_sample_idxs)

        # Create a mapping of sample_idx to location in the dataset
        val_window_sample_idxs = []
        # for vid_idx in range(len(val_X)):
        #     for window_idx in range(len(val_X[vid_idx])):
        #         val_window_sample_idxs.append((vid_idx, window_idx))
        for vid_idx in range(len(val_X)):
            max_win = min(len(val_X[vid_idx]), len(val_Y[vid_idx]))
            # print(f'[Debug] len(val_X[{vid_idx}]) = {len(val_X[vid_idx])}')
            # print(f'[Debug] len(val_Y[{vid_idx}]) = {len(val_Y[vid_idx])}')
            for window_idx in range(max_win):
                val_window_sample_idxs.append((vid_idx, window_idx))
        val_window_sample_idxs = torch.tensor(val_window_sample_idxs, dtype=torch.long)
        val_num_samples = len(val_window_sample_idxs)
        
        # only optimize over the classification head
        optimizer = torch.optim.Adam(self.res_head.parameters(), weight_decay=decay, lr=lr)
        # optimizer = torch.optim.Adam(self.cls_head.parameters(), weight_decay=decay, lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, min_lr=lr*1e-3)
        stopper = EarlyStopping(patience=5, min_delta=0.0001, direction="max")

        
        train_history = []
        val_history = []

        for epoch_idx in tqdm(range(num_epochs)):
            # train
            self.res_head.train()
            epoch_loss = 0

            batch_idx = 0
            shuffled_idxs = torch.randperm(train_num_samples, dtype=torch.long)
            while batch_idx*bz < train_num_samples:

                batch_st_idx = batch_idx*bz
                batch_end_idx = batch_st_idx+bz
                batch_sample_idxs = shuffled_idxs[batch_st_idx:batch_end_idx]

                print(
                        f"[DEBUG] batch_idx={batch_idx}, "
                        f"st={batch_st_idx}, ed={batch_end_idx}, "
                        f"len(batch_sample_idxs)={len(batch_sample_idxs)}"
                    )

                
                window_idxs = train_window_sample_idxs[batch_sample_idxs]
                print("batch_sample_idxs.device:", batch_sample_idxs.device)
                print("train_window_sample_idxs.device:", train_window_sample_idxs.device)
                print("window_idxs.shape:", window_idxs.shape)
                print("window_idxs:", window_idxs)

                samples_X, samples_Y = [], []
                for vid_idx, window_idx in window_idxs:
                    samples_X.append(train_X[vid_idx][window_idx:window_idx+1])
                    samples_Y.append(train_Y[vid_idx][window_idx:window_idx+1])

                if len(samples_X) == 0:
                    print("[ERROR] Empty batch detected")
                    print("batch_idx:", batch_idx)
                    print("batch_sample_idxs:", batch_sample_idxs)
                    continue   # 或 break

                samples_X = torch.cat(samples_X, dim=0).to(device)
                samples_Y = torch.cat(samples_Y, dim=0).to(device)

                optimizer.zero_grad()
                y_pred_logits = self.network(samples_X)
                loss = self.calc_loss(y_pred_logits, samples_Y, Y_cls_wts)
                loss.backward() # accumulate loss
                epoch_loss += loss

                optimizer.step()
                batch_idx += 1

            # batch_idx is also a count for num_batches
            print(f"Epoch {epoch_idx+1} loss: {epoch_loss / batch_idx}")

            # validate
            self.res_head.eval()
            val_loss = 0
            with torch.no_grad():
                batch_idx = 0
                shuffled_idxs = torch.randperm(val_num_samples, dtype=torch.long)
                while batch_idx*bz < val_num_samples:

                    batch_st_idx = batch_idx*bz
                    batch_end_idx = batch_st_idx+bz
                    batch_sample_idxs = shuffled_idxs[batch_st_idx:batch_end_idx]
                    
                    window_idxs = val_window_sample_idxs[batch_sample_idxs]
                    samples_X, samples_Y = [], []
                    for vid_idx, window_idx in window_idxs:
                        samples_X.append(val_X[vid_idx][window_idx:window_idx+1])
                        samples_Y.append(val_Y[vid_idx][window_idx:window_idx+1])
                    samples_X = torch.cat(samples_X, dim=0).to(device)
                    samples_Y = torch.cat(samples_Y, dim=0).to(device)
                    print(
                        f"[DEBUG] samples_X: {samples_X.shape}, "
                        f"samples_Y: {samples_Y.shape}"
                    )


                    y_pred_logits = self.network(samples_X)
                    loss = self.calc_val_loss(y_pred_logits, samples_Y)
                    val_loss += loss

                    batch_idx += 1

            val_loss /= batch_idx
            print(f"Epoch {epoch_idx+1} validation loss: {val_loss}")
            scheduler.step(val_loss)
            stopper.step(val_loss, epoch_idx, self.network)

            train_history.append((epoch_idx+1, (epoch_loss / batch_idx).item()))
            val_history.append((epoch_idx+1, val_loss.item()))

            if stopper.early_stop:
                print("Early stopping.")
                break
        
        stopper.load_best_model(self.network)
        print(f"Best epoch {stopper.best_epoch + 1}: Best score: {stopper.get_best_score()}")
        
        # 返回train_history, val_history,stopper.best_epoch方便绘制best score曲线
        return train_history, val_history,stopper.best_epoch
    
    def predict(self, X,Y=None): # 添加Y参数用于对齐
        windows_per_eval_batch = 16
        self.res_head.eval()
        with torch.no_grad():
            preds = []
            # for sample in tqdm(X):
            #     sample = self._preprocess_input(sample).to(torch.float)
            for idx, sample in enumerate(tqdm(X)):  # 使用idx
                sample = self._preprocess_input(sample).to(torch.float)
                
                # 如果提供了Y，截断预测到Y的长度
                if Y is not None:
                    max_len = len(Y[idx])  # 改为idx，不是id
                    sample = sample[:max_len]
                
                # need to batch by window since entire video doesnt all fit at once
                y_pred_logits = []
                for window_idx in range(0, len(sample), windows_per_eval_batch):
                    window = sample[window_idx:window_idx+windows_per_eval_batch].to(device)
                    window_logits = self.network(window)
                    y_pred_logits.append(window_logits)
                y_pred_logits = torch.cat(y_pred_logits, dim=0)
                preds.append(torch.argmax(y_pred_logits, dim=-1).detach().cpu().numpy())
            return preds


    def save(self, output_dir):
        model_dir = os.path.join(output_dir, "model")
        os.makedirs(model_dir, exist_ok=True)

        torch.save(self.network.state_dict(), 
                   os.path.join(model_dir, f"weights.pth"))
        
        params = {
            "num_classes": self.num_classes,
            "model_name": self.model_name
        }
        params_fp = os.path.join(model_dir, "params.pkl")
        with open(params_fp, "wb") as fs:
            pickle.dump(params, fs)

        print(f"Model saved: {model_dir}")
        return model_dir


    def load(output_dir):
        model_dir = os.path.join(output_dir, "model")
        params_fp = os.path.join(model_dir, "params.pkl")
        with open(params_fp, "rb") as fs:
            params = pickle.load(fs)
        print(f"Loading with params {params}")
        model = X3D(**params)
        model.network.load_state_dict(
            torch.load(os.path.join(model_dir, f"weights.pth")))
        return model
