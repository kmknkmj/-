import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 设置随机种子确保结果可复现
torch.manual_seed(42)
np.random.seed(42)


# 加载类别名称
def load_class_names(file_path):
    with open(file_path, 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    return class_names


# 定义模型架构（必须与训练时的模型一致）
def initialize_model(num_classes):
    model = models.resnet50(pretrained=False)

    # 修改全连接层以适应我们的分类任务
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes)
    )

    return model


# 图像预处理
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)  # 添加批次维度
    return image


# 预测单张图像
def predict_image(model, image_path, class_names, device):
    model.eval()  # 设置为评估模式

    # 预处理图像
    image = preprocess_image(image_path)
    image = image.to(device)

    # 进行预测
    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    # 获取预测结果
    predicted_class = class_names[predicted_idx.item()]
    confidence_percent = confidence.item() * 100

    return predicted_class, confidence_percent


# 批量预测文件夹中的所有图像
def predict_folder(model, folder_path, class_names, device):
    results = []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            image_path = os.path.join(folder_path, filename)

            try:
                predicted_class, confidence = predict_image(model, image_path, class_names, device)
                results.append((filename, predicted_class, confidence))
                print(f"图像: {filename} | 预测类别: {predicted_class} | 置信度: {confidence:.2f}%")
            except Exception as e:
                print(f"处理图像 {filename} 时出错: {str(e)}")

    return results


# 显示预测结果（带可视化）
def visualize_predictions(results, folder_path, class_names, top_n=5):
    plt.figure(figsize=(15, 10))

    for i, (filename, predicted_class, confidence) in enumerate(results[:top_n]):
        image_path = os.path.join(folder_path, filename)
        image = Image.open(image_path).convert('RGB')

        plt.subplot(1, top_n, i + 1)
        plt.imshow(image)
        plt.title(f"{predicted_class}\n{confidence:.2f}%")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# 主函数
def main():
    # 设置参数
    model_path = r"D:\python\中草药识别\中草药datas\herb_classification_model.pth"  # 模型文件路径
    class_names_path = r"D:\python\中草药识别\中草药datas\class_names.txt"  # 类别名称文件路径
    image_path = r"C:\Users\up_16\Desktop\机器学习\中草药识别\中草药datas\Gancao\GancaoGancaoGancaoIMG_20200719_172833.jpg" # 测试图像路径
    test_folder = r"D:\python\中草药识别\text"  # 测试图像文件夹路径（用于批量预测）
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"使用设备: {device}")

    # 加载类别名称
    class_names = load_class_names(class_names_path)
    num_classes = len(class_names)
    print(f"已加载 {num_classes} 个类别: {class_names}")

    # 初始化模型并加载权重
    model = initialize_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    print(f"已加载模型: {model_path}")

    # 预测单张图像
    if os.path.isfile(image_path):
        print(f"\n预测单张图像: {image_path}")
        predicted_class, confidence = predict_image(model, image_path, class_names, device)
        print(f"预测结果: {predicted_class} | 置信度: {confidence:.2f}%")

        # 可视化单张图像预测结果
        plt.figure(figsize=(8, 6))
        image = Image.open(image_path).convert('RGB')
        plt.imshow(image)
        plt.title(f"预测结果: {predicted_class}\n置信度: {confidence:.2f}%")
        plt.axis('off')
        plt.show()

    # 批量预测文件夹中的图像
    if os.path.isdir(test_folder):
        print(f"\n批量预测文件夹中的图像: {test_folder}")
        results = predict_folder(model, test_folder, class_names, device)

        # 可视化前几张图像的预测结果
        if results:
            visualize_predictions(results, test_folder, class_names)


if __name__ == "__main__":
    main()