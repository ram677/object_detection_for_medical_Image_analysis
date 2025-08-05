# 🩺 Object Detection for Medical Image Analysis using YOLOv5

## 🧪 Project Overview

This project implements a deep learning-based **object detection system** for **medical image analysis** using the **YOLOv5** architecture. The goal is to detect and localize abnormalities (like tumors or lesions) in medical images with high accuracy and efficiency.

The entire pipeline—from dataset loading to model training, evaluation, and inference—is built using **PyTorch** and the official **YOLOv5** implementation.

---

## ⚙️ Tools and Technologies

- **Model**: YOLOv5 (You Only Look Once v5)
- **Framework**: PyTorch
- **Notebook Environment**: Jupyter / Google Colab
- **Languages**: Python 3.x
- **Libraries Used**: `torch`, `matplotlib`, `cv2`, `numpy`, `pandas`, `os`, `shutil`

---

## 📂 Dataset

The dataset used is tailored for medical object detection. It includes images annotated with bounding boxes for different medical findings.

- Images are stored in standard image formats (e.g., `.jpg`, `.png`).
- Annotations are provided in YOLO format (`.txt` files with class and bounding box info).

---

## 📌 Key Features

- 📁 Organized data into YOLOv5 folder structure
- 🔧 Configured custom dataset training
- 📉 Model training with augmentation, batch size control, and checkpoints
- 🧪 Evaluation using metrics like precision, recall, mAP
- 🖼️ Visual inference on test images with bounding box outputs

---

## 🚀 Steps Performed

1. **YOLOv5 Installation and Setup**
   - Cloned YOLOv5 repository and installed dependencies

2. **Data Preparation**
   - Converted annotations to YOLO format
   - Created `train`, `val`, and `test` splits
   - Generated YAML config file for custom data

3. **Model Training**
   - Used `yolov5s.yaml` or custom architecture
   - Set epochs, batch size, and image size
   - Monitored training metrics (losses, mAP)

4. **Evaluation and Inference**
   - Evaluated on validation data
   - Inference on new images with detection overlays

---

## 📊 Evaluation Results

### Classification Report:

```
              precision    recall  f1-score   support

         NRG     0.9478    0.8961    0.9212       385
          RG     0.9015    0.9506    0.9254       385

    accuracy                         0.9234       770
   macro avg     0.9246    0.9234    0.9233       770
weighted avg     0.9246    0.9234    0.9233       770
```

### Confusion Matrix:

```
[[345  40]
 [ 19 366]]
```

---

## 📌 Note

- Make sure to use GPU (Colab or local CUDA) for faster training.
- This project can be extended to support multi-class detection or integrated into a clinical support tool.