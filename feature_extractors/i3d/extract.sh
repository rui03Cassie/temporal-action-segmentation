#!/bin/bash
#PBS -N extract_i3d         
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1  
#PBS -l walltime=20:00:00    
#PBS -j oe        
#PBS -q normal

# 进入提交任务时的工作目录
cd $PBS_O_WORKDIR

# 进入 video_features 目录
cd /home/users/ntu/lchen046/video_features


# 激活虚拟环境
module load miniforge3
conda activate video_features

# === 设置训练参数 ===
feature_type='i3d'
on_extraction='save_numpy'
# file_with_video_paths='./video_paths_gtea.txt'
# file_with_video_paths='./video_paths_gtea.txt'
file_with_video_paths='./video_paths_desk.txt'
# file_with_video_paths='./remaining_videos.txt'
# video_paths='[./sample/v_ZNVhz7ctTq0.mp4, ./sample/v_GGSY1Qvo990.mp4]'

nvidia-smi

echo "Start extracting: $feature_type,on_extraction:$on_extraction,path:$file_with_video_paths "

python main.py \
    feature_type=$feature_type \
    on_extraction=$on_extraction \
    device="cuda:0" \
    file_with_video_paths=$file_with_video_paths



