#!/bin/bash
#PBS -N X3D_Training          

#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1  
#PBS -l walltime=5:00:00    

# 创建输出目录（如果不存在）
OUTPUT_DIR="$PBS_O_WORKDIR/job_out"
# mkdir -p "$OUTPUT_DIR"

# 生成带时间戳的文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
JOB_NAME="x3d_train_${TIMESTAMP}"

# 指定输出到job_out文件夹
#PBS -o ${OUTPUT_DIR}/${JOB_NAME}.out
#PBS -e ${OUTPUT_DIR}/${JOB_NAME}.err
#PBS -j oe    

#PBS -q normal                 

# 进入提交任务时的工作目录
cd $PBS_O_WORKDIR

# 进入 x3d_try 目录
cd x3d_try

# 激活虚拟环境
source .venv/bin/activate

# 
python main.py --dataset cropped_videos_2
