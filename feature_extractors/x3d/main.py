import argparse
from glob import glob
import os
from pathlib import Path
import random
import shutil
import torch
from tqdm import tqdm
from typing import List
from torchvision.io import read_video
import numpy as np  
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold



from model1 import X3D
from paths import DATA_DIR, OUTPUT_DIR

# reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


def convert_to_idxs(Y:List[np.ndarray]):
    # fit
    lbl2idx_map = {}
    Y_idx = []
    for vid in Y:
        lbl_idx_arr = []
        for frame_lbl in vid:
            if frame_lbl not in lbl2idx_map:
                lbl2idx_map[frame_lbl] = len(lbl2idx_map)
            lbl_idx_arr.append(lbl2idx_map[frame_lbl])
        Y_idx.append(np.array(lbl_idx_arr, dtype=int))

    return lbl2idx_map, Y_idx


def load_labels(label_fp):
    out = []
    with open(label_fp, mode="r") as fs:
        for line in fs:
            out.append(line.rstrip())
    return out


def load_dataset(dataset):
    dataset_dir = os.path.join(DATA_DIR, dataset)
    mp4_files = glob(os.path.join(dataset_dir, "*.mp4"))
    vid_names = [ Path(fn).stem for fn in mp4_files ]

    X, Y = [], []
    for vid_name in vid_names:
        X.append(os.path.join(dataset_dir, f"{vid_name}.mp4"))
        Y.append(load_labels(os.path.join(dataset_dir, f"{vid_name}.txt")))

    return vid_names, X, Y
    # return vid_names[:5], X[:5], Y[:5]


def save_idx2lbl_map(dataset, idx2lbl_map):
    dataset_dir = os.path.join(DATA_DIR, dataset)
    map_fp = os.path.join(dataset_dir, "idx2lbl.txt")
    with open(map_fp, mode="w") as fs:
        for cls_idx in range(len(idx2lbl_map)):
            fs.write(f"{cls_idx} {idx2lbl_map[cls_idx]}")
            fs.write("\n")


def save_vid_names(vid_names, save_dir, vid_names_fn):
    vid_names_fp = os.path.join(save_dir, vid_names_fn)
    with open(vid_names_fp, mode="w") as fs:
        for vid_name in vid_names:
            fs.write(vid_name)
            fs.write("\n")


def replace_dir(dirpath):
    if os.path.exists(dirpath):
        shutil.rmtree(dirpath)
    os.makedirs(dirpath)


def save_vid_preds(Y_pred_idx, idx2lbl, vid_names, save_dir):
    for vid_idx, vid_name in enumerate(vid_names):
        vid_preds_fp = os.path.join(save_dir, f"{vid_name}.txt")
        with open(vid_preds_fp, mode="w") as fs:
            for cls_idx in Y_pred_idx[vid_idx]:
                fs.write(idx2lbl[cls_idx])
                fs.write("\n")


def main():
    # load arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str)
    args = parser.parse_args()

    # 使用增强的加载函数
    # vid_names, X, Y = load_dataset_with_validation(args.dataset)
    # load dataset
    vid_names, X, Y = load_dataset(args.dataset)
    lbl2idx_map, Y = convert_to_idxs(Y)
    idx2lbl_map = { v:k for k,v in lbl2idx_map.items() }
    save_idx2lbl_map(args.dataset, idx2lbl_map)

    num_classes = len(lbl2idx_map)
    cls_lbls = [ idx2lbl_map[cls_idx] for cls_idx in range(num_classes) ] # for conf matrix display

    # split to k-fold train validation
    # num_folds = 4
    # total_fold_acc = 0
    # total_fold_f1 = 0
    # for fold_idx in range(num_folds):
    #     # for each fold, train, evaluate and save
    #     vid_names_train, vid_names_test, \
    #     X_train, X_test, \
    #     Y_train, Y_test = train_test_split(vid_names, X, Y, 
    #                                        train_size=0.8,
    #                                        shuffle=True)
    
    # # 使用 StratifiedKFold
    # num_folds = 4
    # skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)

    # # Y_flat 用于 StratifiedKFold，取每段视频中出现最多的标签
    # Y_flat = np.array([np.bincount(y).argmax() for y in Y])


    # total_fold_acc = 0
    # total_fold_f1 = 0

    # for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, Y_flat)):  
    #     print(f"\n===== Fold {fold_idx + 1}/{num_folds} =====")
        
    #     # 根据索引取数据
    #     X_train = [X[i] for i in train_idx]
    #     X_test = [X[i] for i in val_idx]
    #     Y_train = [Y[i] for i in train_idx]
    #     Y_test = [Y[i] for i in val_idx]
    #     vid_names_train = [vid_names[i] for i in train_idx]
    #     vid_names_test = [vid_names[i] for i in val_idx]
        
    # MultilabelStratifiedKFold
    num_folds = 4
    total_fold_acc = 0
    total_fold_f1 = 0

    # multi-hot 记录每个视频中哪些类出现过
    Y_multi = np.zeros((len(Y),num_classes),dtype=int)
    for i,y in enumerate(Y):
        for lab in set(y):  # set 保证去重，只保留“出现过”,只要出现过就标 1
            Y_multi[i,lab] = 1
        
    mskf = MultilabelStratifiedKFold(n_splits=num_folds,shuffle=True,random_state=seed)
    
    for fold_idx, (train_idx, val_idx) in enumerate(mskf.split(X, Y_multi)):  
        print(f"\n===== Fold {fold_idx + 1}/{num_folds} =====")

        # 根据索引取数据
        X_train = [X[i] for i in train_idx]
        X_test = [X[i] for i in val_idx]
        Y_train = [Y[i] for i in train_idx]
        Y_test = [Y[i] for i in val_idx]
        vid_names_train = [vid_names[i] for i in train_idx]
        vid_names_test = [vid_names[i] for i in val_idx]

        # load model
        model = X3D(num_classes, model_name="x3d_m")
        if fold_idx == 0:
            print(f"Total parameters: {sum(p.numel() for p in model.network.parameters())}")
            print(model.network)
        

        # train model
        # num_epochs = 100
        # bz = 4
        # lr = 1e-4
        # class_head.train(X_train, Y_train,
        #                  num_epochs, bz, lr)

        train_history, val_history,best_epoch =model.train(X_train, Y_train,
                   num_epochs=50,
                   bz=16,
                   lr=1e-3,
                   decay=0.0001)
        
        # evaluate
        # print(f"[Debug]X_train shape: {len(X_train)}")
        # print(f"[Debug]Y_train shape: {len(Y_train)}")
        assert len(X_train) == len(Y_train), f"样本数不匹配: X={len(X_train)}, Y={len(Y_train)}"

        train_preds, train_acc, train_f1, train_conf_matrix = eval(model, X_train, Y_train,num_classes)
        test_preds, test_acc, test_f1, test_conf_matrix = eval(model, X_test, Y_test,num_classes)
        
        # 保存每类 F1-score 柱状图
        fold_dirp = os.path.join(OUTPUT_DIR, args.dataset, f"fold_{fold_idx}")
        os.makedirs(fold_dirp, exist_ok=True)  # 先创建目录
        
        plt.figure(figsize=(10,6))
        plt.bar(cls_lbls, test_f1)
        plt.xlabel("Class")
        plt.ylabel("F1 Score")
        plt.ylim(0,1)
        plt.title(f"Per-class F1 Scores - Fold {fold_idx}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(fold_dirp, f"f1_scores_fold{fold_idx}.png"))
        plt.close()


        print("train_conf_matrix:",train_conf_matrix)
        print("test_conf_matrix:",test_conf_matrix)

        # check which class lost in test data
        Y_test_all = np.concatenate(Y_test)
        present_classes = np.unique(Y_test_all)
        missing_classes = set(range(num_classes)) - set(present_classes)
        if missing_classes:
            print("Missing class in test data:", [cls_lbls[c] for c in sorted(missing_classes)])
        else:
            print("all classes are in test data")

        os.makedirs(fold_dirp, exist_ok=True)

        save_vid_names(vid_names_train, fold_dirp, "vid_names_train.txt")
        save_vid_names(vid_names_test, fold_dirp, "vid_names_test.txt")

        preds_train_dirp = os.path.join(fold_dirp, "preds_train"); replace_dir(preds_train_dirp)
        save_vid_preds(train_preds, idx2lbl_map, vid_names_train, preds_train_dirp)

        preds_test_dirp = os.path.join(fold_dirp, "preds_test"); replace_dir(preds_test_dirp)
        save_vid_preds(test_preds, idx2lbl_map, vid_names_test, preds_test_dirp)

        model.save(fold_dirp)
        
        print(f"Fold {fold_idx} train score: {train_acc*100}% accuracy. {train_f1} f1 score.")
        print(f"Fold {fold_idx} test score: {test_acc*100}% accuracy. {test_f1} f1 score.")
        ConfusionMatrixDisplay(test_conf_matrix, display_labels=cls_lbls).plot()
        
        # 保存混淆矩阵热力图
        plt.figure(figsize=(8,6))
        plt.imshow(test_conf_matrix, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix - Fold {fold_idx}")
        plt.colorbar()

        tick_marks = range(len(cls_lbls))
        plt.xticks(tick_marks, cls_lbls, rotation=45)
        plt.yticks(tick_marks, cls_lbls)

        # 在每个格子里写数字
        thresh = test_conf_matrix.max() / 2
        for i in range(test_conf_matrix.shape[0]):
            for j in range(test_conf_matrix.shape[1]):
                plt.text(j, i, format(test_conf_matrix[i, j], "d"),
                        ha="center", va="center",
                        color="white" if test_conf_matrix[i, j] > thresh else "black")

        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(os.path.join(fold_dirp, f"conf_matrix_fold{fold_idx}.png"))
        plt.close()



        total_fold_acc += test_acc
        total_fold_f1 += test_f1

        # 训练过程可视化
        epochs, train_losses = zip(*train_history)
        _, val_scores = zip(*val_history)

        plt.figure()
        plt.plot(epochs, train_losses, label="Train Loss")
        plt.plot(epochs, val_scores, label="Validation Accuracy")
        plt.axvline(best_epoch+1, color="r", linestyle="--", label="Best Epoch")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.title(f"Training Curve - Fold {fold_idx}")
        plt.legend()
        plt.savefig(os.path.join(fold_dirp, f"training_curve_fold{fold_idx}.png"))
        plt.close()
        
    print(f"Ave. fold scores: {total_fold_acc/num_folds*100}% accuracy. {total_fold_f1/num_folds} f1 score.")


def eval(class_head, X, Y,num_classes):
    # print(f"[Debug]eval函数输入 - X length: {len(X)}, Y length: {len(Y)}")      
    Y_pred_lbl = class_head.predict(X,Y) # 传入Y用于对齐
    acc = calc_acc(Y_pred_lbl, Y)
    f1 = calc_f1(Y_pred_lbl, Y,num_classes)
    conf_matrix = calc_conf_matrix(Y_pred_lbl, Y,num_classes)
    # print(f"[Debug]Y_pred shape: {len(Y_pred_lbl)}")
    # print(f"[Debug]Y shape: {len(Y)}")
    return Y_pred_lbl, acc, f1, conf_matrix


def calc_acc(Y_pred, Y):
    assert len(Y_pred) == len(Y)
    Y_pred = np.concatenate(Y_pred)
    Y = np.concatenate(Y)
    total_frames = len(Y)
    total_correct = np.sum(Y_pred == Y)
    return total_correct/total_frames


def calc_f1(Y_pred, Y,num_classes):
    assert len(Y_pred) == len(Y)
    Y_pred = np.concatenate(Y_pred)
    Y = np.concatenate(Y)
    return f1_score(Y, Y_pred, average=None,labels=list(range(num_classes)),zero_division=0) # set zero_division to fix the warning


def calc_conf_matrix(Y_pred, Y,num_classes):
    assert len(Y_pred) == len(Y)
    Y_pred = np.concatenate(Y_pred)
    Y = np.concatenate(Y)
    return confusion_matrix(Y, Y_pred,labels=list(range(num_classes)))


# if __name__ == "__main__":
#     main()

main()