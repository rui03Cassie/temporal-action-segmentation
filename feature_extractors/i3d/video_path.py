import os

# 视频文件所在的文件夹
video_folder = '/home/users/ntu/lchen046/scratch/dataset/desk_videos'
# video_folder = '/home/users/ntu/lchen046/scratch/dataset/gtea_videos'
#'/home/users/ntu/lchen046/x3d_try/dataset/fixed_order'
#'/home/users/ntu/lchen046/x3d_try/dataset/lb_assembly/Long_Video/KK_Asembly_Video-202507'
# "/home/users/ntu/lchen046/x3d_try/dataset/ltb_assembly"

# 输出文本文件路径
output_txt = "video_paths_desk.txt"

# 支持的视频后缀名
video_exts = (".mp4", ".avi", ".mov", ".mkv")  # 可以按需添加

# 遍历文件夹，收集视频文件路径
video_paths = []
for root, dirs, files in os.walk(video_folder):
    for file in files:
        if file.lower().endswith(video_exts):
            full_path = os.path.join(root, file)
            # 转成相对路径，如果你想要绝对路径可以去掉下面这一行
            full_path = os.path.relpath(full_path)
            video_paths.append(full_path)

# 写入文本文件
with open(output_txt, "w") as f:
    for path in video_paths:
        f.write(path + "\n")

print(f"找到 {len(video_paths)} 个视频文件，已写入 {output_txt}")
