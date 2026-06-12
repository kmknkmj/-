import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam

# 设置随机种子确保结果可复现
tf.random.set_seed(42)
np.random.seed(42)

# 数据路径配置
DATA_DIR = r"D:\python\中草药识别"  # 修改为你的数据目录
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_SAVE_PATH = 'herb_classifier_model.h5'
HISTORY_SAVE_PATH = 'training_history.csv'

# 图像参数
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = len(os.listdir(TRAIN_DIR)) if os.path.exists(TRAIN_DIR) else 10  # 自动检测类别数

# 数据增强和预处理
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1. / 255)

# 加载训练数据
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)


# 构建模型 - 使用EfficientNetB0作为基础模型
def build_model(input_shape, num_classes):
    # 加载预训练模型（不包含顶部分类器）
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )

    # 冻结基础模型的大部分层，只训练最后几层
    for layer in base_model.layers[:-10]:
        layer.trainable = False

    # 添加自定义分类头
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    # 编译模型
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# 创建模型
model = build_model((*IMG_SIZE, 3), NUM_CLASSES)
model.summary()

# 设置回调函数
callbacks_list = [
    callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=0.000001,
        verbose=1
    )
]

# 训练模型
history = model.fit(
    train_generator,
    epochs=50,
    validation_data=validation_generator,
    callbacks=callbacks_list
)

# 保存训练历史
history_df = pd.DataFrame(history.history)
history_df.to_csv(HISTORY_SAVE_PATH, index=False)


# 绘制训练和验证图表
def plot_training_history(history):
    plt.figure(figsize=(12, 4))

    # 绘制损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 绘制准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_plots.png')
    plt.show()


# 绘制图表
plot_training_history(history)

# 加载最佳模型进行评估
best_model = models.load_model(MODEL_SAVE_PATH)

# 在验证集上评估模型
validation_loss, validation_acc = best_model.evaluate(validation_generator)
print(f'Validation Accuracy: {validation_acc:.2f}%')
print(f'Validation Loss: {validation_loss:.4f}')

# 生成分类报告
validation_preds = best_model.predict(validation_generator)
validation_preds_classes = np.argmax(validation_preds, axis=1)
true_classes = validation_generator.classes
class_labels = list(validation_generator.class_indices.keys())

print("\n分类报告:")
print(classification_report(true_classes, validation_preds_classes, target_names=class_labels))

# 绘制混淆矩阵
plt.figure(figsize=(12, 10))
cm = confusion_matrix(true_classes, validation_preds_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('预测类别')
plt.ylabel('真实类别')
plt.title('混淆矩阵')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()


# 推理函数 - 用于单张图像预测
def predict_herb(image_path, model, img_size=(224, 224)):
    # 加载并预处理图像
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # 创建批次维度
    img_array = img_array / 255.0  # 归一化

    # 预测
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    # 获取类别名称
    class_names = list(train_generator.class_indices.keys())
    predicted_label = class_names[predicted_class]

    return {
        'predicted_class': predicted_class,
        'predicted_label': predicted_label,
        'confidence': f'{confidence:.2f}%',
        'all_predictions': {class_names[i]: f'{p * 100:.2f}%' for i, p in enumerate(predictions[0])}
    }


# 示例：对测试集中的图像进行推理
if os.path.exists(TEST_DIR):
    test_images = [os.path.join(TEST_DIR, f) for f in os.listdir(TEST_DIR)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if test_images:
        print("\n推理示例:")
        for img_path in test_images[:3]:  # 仅展示前3张图像的预测结果
            result = predict_herb(img_path, best_model)
            print(f"\n图像: {os.path.basename(img_path)}")
            print(f"预测类别: {result['predicted_label']}")
            print(f"置信度: {result['confidence']}")
            print("所有类别预测概率:")
            for label, conf in result['all_predictions'].items():
                print(f"  - {label}: {conf}")
    else:
        print("测试目录中没有找到图像文件。")
else:
    print("测试目录不存在，请检查路径。")

print("\n训练和推理过程已完成!")