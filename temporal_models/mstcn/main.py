#!/usr/bin/python2.7

import torch
from model import Trainer
from batch_gen import BatchGenerator
import os
import argparse
import random


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 1538574472
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True

parser = argparse.ArgumentParser()
parser.add_argument('--action', default='train')
parser.add_argument('--dataset', default="gtea")
parser.add_argument('--split', default='1')

args = parser.parse_args()

num_stages = 4
num_layers = 10
num_f_maps = 64
features_dim = 2048
bz = 1
lr = 0.0005
num_epochs = 50

# use the full temporal resolution @ 15fps
sample_rate = 1
# sample input features @ 15fps instead of 30 fps
# for 50salads, and up-sample the output to 30 fps
if args.dataset == "50salads":
    sample_rate = 2

# vid_list_file = "./data/"+args.dataset+"/splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./data/"+args.dataset+"/splits/test.split"+args.split+".bundle"
# features_path = "./data/"+args.dataset+"/features/"
# gt_path = "./data/"+args.dataset+"/groundTruth/"

# mapping_file = "./data/"+args.dataset+"/mapping.txt"

# model_dir = "./models/"+args.dataset+"/split_"+args.split
# results_dir = "./results/"+args.dataset+"/split_"+args.split
    
# base model data path
# vid_list_file = "/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/"+args.dataset+"/splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/"+args.dataset+"/splits/test.split"+args.split+".bundle"
# features_path = "/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/"+args.dataset+"/features/"
# gt_path = "/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/"+args.dataset+"/groundTruth/"

# mapping_file = "/home/users/ntu/lchen046/scratch/TimestampActionSeg/data/"+args.dataset+"/mapping.txt"

# model_dir = "./models_base/"+args.dataset+"/split_"+args.split
# results_dir = "./results_base/"+args.dataset+"/split_"+args.split

# our feature with padding/padding_32/padding_64
# vid_list_file = "./data_padding_64/"+args.dataset+"/splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./data_padding_64/"+args.dataset+"/splits/test.split"+args.split+".bundle"
# features_path = "./data_padding_64/"+args.dataset+"/features/"
# gt_path = "./data_padding_64/"+args.dataset+"/groundTruth/"

# mapping_file = "./data_padding_64/"+args.dataset+"/mapping.txt"

# model_dir = "./model_padding_64/"+args.dataset+"/split_"+args.split
# results_dir = "./results_padding_64/"+args.dataset+"/split_"+args.split
    
# vid_list_file = "./data_padding_80_sr/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./data_padding_80_sr/"+"splits/test.split"+args.split+".bundle"
# features_path = "./data_padding_80_sr/"+"features/"
# gt_path = "./data_padding_80_sr/"+"groundTruth/"

# mapping_file = "./data_padding_80_sr/"+"mapping.txt"

# model_dir = "./model_padding_80_sr/"+"split_"+args.split
# results_dir = "./results_padding_80_sr/"+"split_"+args.split

# vid_list_file = "./desk/data_padding_10_desk/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./desk/data_padding_10_desk/"+"splits/test.split"+args.split+".bundle"
# features_path = "./desk/data_padding_10_desk/"+"features/"
# gt_path = "./desk/data_padding_10_desk/"+"groundTruth/"

# mapping_file = "./desk/data_padding_10_desk/"+"mapping.txt"

# model_dir = "./desk/model_padding_10_desk/"+"split_"+args.split
# results_dir = "./desk/results_padding_10_desk/"+"split_"+args.split

# vid_list_file = "./desk/data_aligned_80_desk_sr/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./desk/data_aligned_80_desk_sr/"+"splits/test.split"+args.split+".bundle"
# features_path = "./desk/data_aligned_80_desk_sr/"+"features/"
# gt_path = "./desk/data_aligned_80_desk_sr/"+"groundTruth/"

# mapping_file = "./desk/data_aligned_80_desk_sr/"+"mapping.txt"

# model_dir = "./desk/model_aligned_80_desk_sr/"+"split_"+args.split
# results_dir = "./desk/results_aligned_80_desk_sr/"+"split_"+args.split


 
# vid_list_file = "./x3d_desk/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./x3d_desk/"+"splits/test.split"+args.split+".bundle"
# features_path = "./x3d_desk/"+"features/"
# gt_path = "./x3d_desk/"+"groundTruth/"

# mapping_file = "./x3d_desk/"+"mapping.txt"

# model_dir = "./model_x3d_desk/"+"split_"+args.split
# results_dir = "./results_x3d_desk/"+"split_"+args.split
    

# /home/users/ntu/lchen046/scratch/ms-tcn/x3d_output_desk/x3d_desk_80_sr
# vid_list_file = "./x3d_output_desk/x3d_desk_80_sr/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./x3d_output_desk/x3d_desk_80_sr/"+"splits/test.split"+args.split+".bundle"
# features_path = "./x3d_output_desk/x3d_desk_80_sr/"+"features/"
# gt_path = "./x3d_output_desk/x3d_desk_80_sr/"+"groundTruth/"

# mapping_file = "./x3d_output_desk/x3d_desk_80_sr/"+"mapping.txt"

# model_dir = "./x3d_output_desk/model_x3d_desk_80_sr/"+"split_"+args.split
# results_dir = "./x3d_output_desk/results_x3d_desk_80_sr/"+"split_"+args.split

vid_list_file = "./prepared/i3d_desk_10/"+"splits/train.split"+args.split+".bundle"
vid_list_file_tst = "./prepared/i3d_desk_10/"+"splits/test.split"+args.split+".bundle"
features_path = "./prepared/i3d_desk_10/"+"features/"
gt_path = "./prepared/i3d_desk_10/"+"groundTruth/"

mapping_file = "./prepared/i3d_desk_10/"+"mapping.txt"


model_dir = "./models/i3d/model_i3d_10_desk/"+"split_"+args.split
results_dir = "./results/i3d/results_i3d_10_desk/"+"split_"+args.split

# vid_list_file = "./prepared/x3d_desk_80/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./prepared/x3d_desk_80/"+"splits/test.split"+args.split+".bundle"
# features_path = "./prepared/x3d_desk_80/"+"features/"
# gt_path = "./prepared/x3d_desk_80/"+"groundTruth/"

# mapping_file = "./prepared/x3d_desk_80/"+"mapping.txt"

# model_dir = "./models/x3d/model_x3d_80_desk/"+"split_"+args.split
# results_dir = "./results/x3d/results_x3d_80_desk/"+"split_"+args.split

# vid_list_file = "./prepared/x3d_kk_10/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./prepared/x3d_kk_10/"+"splits/test.split"+args.split+".bundle"
# features_path = "./prepared/x3d_kk_10/"+"features/"
# gt_path = "./prepared/x3d_kk_10/"+"groundTruth/"

# mapping_file = "./prepared/x3d_kk_10/"+"mapping.txt"

# model_dir = "./models/x3d/model_x3d_10_kk/"+"split_"+args.split
# results_dir = "./results/x3d/results_x3d_10_kk/"+"split_"+args.split

# vid_list_file = "./prepared/x3d_gtea_10/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./prepared/x3d_gtea_10/"+"splits/test.split"+args.split+".bundle"
# features_path = "./prepared/x3d_gtea_10/"+"features/"
# gt_path = "./prepared/x3d_gtea_10/"+"groundTruth/"

# mapping_file = "./prepared/x3d_gtea_10/"+"mapping.txt"

# model_dir = "./models/x3d/model_x3d_10_gtea/"+"split_"+args.split
# results_dir = "./results/x3d/results_x3d_10_gtea/"+"split_"+args.split

# vid_list_file = "./prepared/x3d_kk_80_sr/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./prepared/x3d_kk_80_sr/"+"splits/test.split"+args.split+".bundle"
# features_path = "./prepared/x3d_kk_80_sr/"+"features/"
# gt_path = "./prepared/x3d_kk_80_sr/"+"groundTruth/"

# mapping_file = "./prepared/x3d_kk_80_sr/"+"mapping.txt"

# model_dir = "./models/x3d/model_x3d_80_kk_sr/"+"split_"+args.split
# results_dir = "./results/x3d/results_x3d_80_kk_sr/"+"split_"+args.split


# vid_list_file = "./prepared/i3d_gtea_56/"+"splits/train.split"+args.split+".bundle"
# vid_list_file_tst = "./prepared/i3d_gtea_56/"+"splits/test.split"+args.split+".bundle"
# features_path = "./prepared/i3d_gtea_56/"+"features/"
# gt_path = "./prepared/i3d_gtea_56/"+"groundTruth/"

# mapping_file = "./prepared/i3d_gtea_56/"+"mapping.txt"

# model_dir = "./models/i3d/model_i3d_56_gtea/"+"split_"+args.split
# results_dir = "./results/i3d/results_i3d_56_gtea/"+"split_"+args.split





if not os.path.exists(model_dir):
    os.makedirs(model_dir)
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

file_ptr = open(mapping_file, 'r')
actions = file_ptr.read().split('\n')[:-1]
file_ptr.close()
actions_dict = dict()
for a in actions:
    actions_dict[a.split()[1]] = int(a.split()[0])

num_classes = len(actions_dict)

trainer = Trainer(num_stages, num_layers, num_f_maps, features_dim, num_classes)
if args.action == "train":
    batch_gen = BatchGenerator(num_classes, actions_dict, gt_path, features_path, sample_rate)
    batch_gen.read_data(vid_list_file)
    trainer.train(model_dir, batch_gen, num_epochs=num_epochs, batch_size=bz, learning_rate=lr, device=device)

if args.action == "predict":
    trainer.predict(model_dir, results_dir, features_path, vid_list_file_tst, num_epochs, actions_dict, device, sample_rate)
