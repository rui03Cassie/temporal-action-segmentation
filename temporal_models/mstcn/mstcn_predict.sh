#!/bin/bash
#PBS -N mstcn         
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1  
#PBS -l walltime=00:30:00    
#PBS -j oe    
#PBS -q normal     

# 进入提交任务时的工作目录
cd $PBS_O_WORKDIR

# 进入 ms-tcn 目录
cd /home/users/ntu/lchen046/scratch/ms-tcn


# 激活虚拟环境
module load miniforge3
conda activate video_features

nvidia-smi

# === 设置训练参数 ===

for split in 1 2 3 4; do
    echo "Processing split${split}"
    python main.py --action=predict --dataset=gtea --split ${split}
done

# python main.py --action=predict --dataset=gtea --split=1
