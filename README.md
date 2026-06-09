# 🌸 Flower Recognition using PyTorch

This repository contains a **PyTorch implementation for flower image classification**. The model is trained to recognize different species of flowers from images using the PyTorch deep learning framework.

---

## 🎯 Objective

The goal of this project is to:

* Build an image classification model using PyTorch.

---

## 🌼 Dataset

This project uses the **Flowers Recognition Dataset**.

### Context

This dataset contains **4,242 images of flowers** collected from **Flickr, Google Images, and Yandex Images**. It can be used to recognize plant species from photographs.

### Content

The images are divided into **five classes**:

* Daisy
* Tulip
* Rose
* Sunflower
* Dandelion

Each class contains approximately **800 images**. The photographs are not high resolution (approximately **320 × 240 pixels**) and are **not resized to a uniform size**, resulting in varying image dimensions and aspect ratios.

| Class        | Description       |
| ------------ | ----------------- |
| 🌼 Daisy     | Daisy flowers     |
| 🌷 Tulip     | Tulip flowers     |
| 🌹 Rose      | Rose flowers      |
| 🌻 Sunflower | Sunflower flowers |
| 🌼 Dandelion | Dandelion flowers |

The dataset provides a **multi-class image classification** task for evaluating deep learning models.

---

## 📂 Project Structure

```text
flower-recognition/
│
├── config/                 # Experiment configurations
│   └── experiment.yaml
│
├── data/                   # Dataset directory
│
├── notebooks/              # Exploratory analysis and visualization
│
├── scripts/                # Training and evaluation scripts
│   ├── train.py
│   └── evaluate.py
│
├── src/                    # Source code
│   ├── datasets/
│   ├── models/
│   ├── training/
│   ├── utils/
│   └── transforms/
│
├── outputs/                # Saved models and results
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Configuration

All experiment settings are managed through:

```text
config/experiment.yaml
```
---

## 🧠 Model Development

The image classification model was implemented using a **Convolutional Neural Network (CNN)**.

 Future extensions may include transfer learning approaches using pre-trained models such as ResNet, EfficientNet, DenseNet, or MobileNet.

---

## 📊 Evaluation

Model performance can be assessed using metrics such as:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Class-wise performance analysis
---

## 🙏 Acknowledgements
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

---     