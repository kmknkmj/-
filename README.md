# 中草药识别 (Chinese Herbal Medicine Recognition)

基于深度学习的**中草药图像识别系统**，使用 PyTorch 和 TensorFlow 两种框架实现。

## 功能

- **训练**: 使用 EfficientNetB0 (TensorFlow) 训练中草药分类模型
- **推理**: 使用 ResNet50 (PyTorch) 对中草药图像进行识别预测
- 支持单张图像预测和批量预测
- 自动生成训练曲线、混淆矩阵等可视化结果

## 项目结构

```
├── main.py           # PyTorch 推理主程序 (ResNet50)
├── 中草药.py          # TensorFlow 训练主程序 (EfficientNetB0)
├── 转移.py            # 图片数据整理工具
├── train/            # 训练数据集
├── text/             # 测试数据集
└── 中草药datas/       # 原始数据及模型文件
```

## 环境依赖

- Python 3.8+
- PyTorch / TensorFlow 2.x
- torchvision
- scikit-learn
- matplotlib / seaborn
- pillow

安装依赖:
```bash
pip install torch torchvision tensorflow scikit-learn matplotlib seaborn pillow pandas tqdm
```

## 使用说明

### 训练模型
修改 `中草药.py` 中的数据路径，然后运行:
```bash
python 中草药.py
```

### 推理预测
确保模型文件 `herb_classification_model.pth` 和类别文件 `class_names.txt` 在 `中草药datas/` 目录下，然后运行:
```bash
python main.py
```

## 注意事项

- 模型文件 (`.pth`, `.h5`) 未包含在仓库中，需单独训练生成或从发布页面下载
- 数据集较大，训练前请确保有足够的存储空间和 GPU 内存
- 推荐使用 CUDA 加速训练和推理

## License

仅供学习和研究使用。
