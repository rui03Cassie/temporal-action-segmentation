#!/bin/bash
#PBS -N X3D_Extract

#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1
#PBS -l walltime=2:00:00

#PBS -q normal

# 输出/错误日志统一放到 job_out 文件夹
#PBS -j oe

nvidia-smi

# 进入提交任务时的工作目录
cd $PBS_O_WORKDIR

# 确保输出目录存在（PBS 提交时若目录不存在，-o/-e 会导致任务直接失败）
mkdir -p job_out

# 进入 x3d 特征提取所在目录（按实际路径修改）
cd /home/users/ntu/lchen046/x3d_try

# 激活虚拟环境
source .venv/bin/activate

# 跑特征提取，读取 x3d.yml 配置（输入/输出路径、model_name 等在 yml 里改）
python extract_x3d.py --config x3d.yml


