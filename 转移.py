import os
import shutil
import glob
from tqdm import tqdm  # 用于显示进度条，需要安装：pip install tqdm

# 源文件夹列表 - 修改为你的文件夹路径
source_folders = [
    r'D:\python\中草药识别\中草药datas\Anxixiang',
    r"D:\python\中草药识别\中草药datas\Baibiandou",
    r"D:\python\中草药识别\中草药datas\Baifan",
    r"D:\python\中草药识别\中草药datas\Bailian",
    r"D:\python\中草药识别\中草药datas\Baimaogen",
    r"D:\python\中草药识别\中草药datas\Baiqian",
    r"D:\python\中草药识别\中草药datas\Baishao"
    r"D:\python\中草药识别\中草药datas\Baizhi",
    r"D:\python\中草药识别\中草药datas\Baiziren",
    r"D:\python\中草药识别\中草药datas\Beishashen",
    r"D:\python\中草药识别\中草药datas\Bibo",
    r"D:\python\中草药识别\中草药datas\Bichengqie",
    r"D:\python\中草药识别\中草药datas\Biejia",
    r"D:\python\中草药识别\中草药datas\Binglang",
    r"D:\python\中草药识别\中草药datas\Cangzhu",
    r"D:\python\中草药识别\中草药datas\Caodoukou",
    r"D:\python\中草药识别\中草药datas\Chenxiang",
    r"D:\python\中草药识别\中草药datas\Chuanlianzi",
    r"D:\python\中草药识别\中草药datas\Chuanmuxiang",
    r"D:\python\中草药识别\中草药datas\Chuanniuxi",
    r"D:\python\中草药识别\中草药datas\Dafupi",
    r"D:\python\中草药识别\中草药datas\Dandouchi",
    r"D:\python\中草药识别\中草药datas\Daoya",
    r"D:\python\中草药识别\中草药datas\Dilong",
    r"D:\python\中草药识别\中草药datas\Dongchongxiacao",
    r"D:\python\中草药识别\中草药datas\Fangfeng",
    r"D:\python\中草药识别\中草药datas\Fanxieye"
    r"D:\python\中草药识别\中草药datas\Fengfang",
    r"D:\python\中草药识别\中草药datas\Gancao",

    # 可添加更多文件夹
]

# 目标文件夹 - 修改为你的目标路径
target_folder = r'D:\python\中草药识别\图片'

# 创建目标文件夹（如果不存在）
os.makedirs(target_folder, exist_ok=True)

# 支持的图片格式
image_extensions = ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff']


# 移动图片函数
def move_images():
    total_files = 0
    moved_files = 0
    skipped_files = 0

    # 统计所有图片文件
    for folder in source_folders:
        for ext in image_extensions:
            total_files += len(glob.glob(os.path.join(folder, f'*.{ext.lower()}')))
            total_files += len(glob.glob(os.path.join(folder, f'*.{ext.upper()}')))

    print(f"找到 {total_files} 个图片文件")

    # 使用进度条显示移动过程
    progress_bar = tqdm(total=total_files, desc="移动图片")

    # 遍历每个源文件夹
    for folder in source_folders:
        # 遍历每种图片格式
        for ext in image_extensions:
            # 处理小写扩展名
            for img_path in glob.glob(os.path.join(folder, f'*.{ext.lower()}')):
                try:
                    # 获取文件名
                    filename = os.path.basename(img_path)
                    # 构建目标路径
                    target_path = os.path.join(target_folder, filename)

                    # 检查文件是否已存在
                    if os.path.exists(target_path):
                        # 如果存在，添加序号避免覆盖
                        base, ext = os.path.splitext(filename)
                        counter = 1
                        while os.path.exists(os.path.join(target_folder, f"{base}_{counter}{ext}")):
                            counter += 1
                        target_path = os.path.join(target_folder, f"{base}_{counter}{ext}")

                    # 移动文件
                    shutil.move(img_path, target_path)
                    moved_files += 1
                    progress_bar.update(1)
                except Exception as e:
                    print(f"无法移动 {img_path}: {e}")
                    skipped_files += 1
                    progress_bar.update(1)

            # 处理大写扩展名
            for img_path in glob.glob(os.path.join(folder, f'*.{ext.upper()}')):
                try:
                    filename = os.path.basename(img_path)
                    target_path = os.path.join(target_folder, filename)

                    if os.path.exists(target_path):
                        base, ext = os.path.splitext(filename)
                        counter = 1
                        while os.path.exists(os.path.join(target_folder, f"{base}_{counter}{ext}")):
                            counter += 1
                        target_path = os.path.join(target_folder, f"{base}_{counter}{ext}")

                    shutil.move(img_path, target_path)
                    moved_files += 1
                    progress_bar.update(1)
                except Exception as e:
                    print(f"无法移动 {img_path}: {e}")
                    skipped_files += 1
                    progress_bar.update(1)

    progress_bar.close()
    print(f"移动完成！共移动 {moved_files} 个文件，跳过 {skipped_files} 个文件")


if __name__ == "__main__":
    move_images()