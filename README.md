# CIFAR-10 Image Recognition Using CNN

A deep learning project that builds a multi-layer Convolutional Neural Network (CNN) to classify images across 10 categories from the CIFAR-10 dataset — achieving **94% test accuracy**.

---

## About the Project

The CIFAR-10 dataset contains **60,000 color images (32×32 px)** split across 10 classes:

| Label | Label | Label | Label | Label |
|-------|-------|-------|-------|-------|
| ✈️ Airplane | 🚗 Automobile | 🐦 Bird | 🐱 Cat | 🦌 Deer |
| 🐶 Dog | 🐸 Frog | 🐴 Horse | 🚢 Ship | 🚛 Truck |

- **50,000** training images  
- **10,000** test images  
- **6,000** images per class  

The challenge: images are tiny (32×32) and visually ambiguous — even humans can struggle. The goal was to build a CNN robust enough to classify them reliably.

---

## What I Built

A custom **deep CNN** using TensorFlow/Keras with the following architecture:

```
Input (32×32×3)
  → Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
  → Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
  → Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
  → Flatten
  → Dense(512, ReLU) → Dropout(0.25)
  → Dense(10, Softmax)
```

**Key design choices:**
- 3 convolutional blocks with progressively increasing filters (32 → 64 → 128)
- **BatchNormalization** after every Conv layer for training stability
- **Dropout (0.25)** at every block to fight overfitting
- **ImageDataGenerator** for on-the-fly data augmentation (horizontal flips, shifts)
- **Adam optimizer** with categorical cross-entropy loss
- Trained for 100 epochs

---

## Results

| Metric | Score |
|--------|-------|
| **Test Accuracy** | **~94%** |
| Optimizer | Adam |
| Epochs | 100 |
| Batch Size | 32 |

### Classification Report

The model produces strong per-class precision, recall, and F1 scores across all 10 categories. Confusion matrix and full report are available in the notebook.

---

## What I Achieved

- Designed and trained a **6-layer deep CNN** from scratch using TensorFlow/Keras
- Implemented **BatchNormalization** and **Dropout** regularization to prevent overfitting
- Applied **real-time data augmentation** (shifts + horizontal flips) via `ImageDataGenerator`
- Achieved **~94% test accuracy** on CIFAR-10 — well above typical baseline CNN results (~70–80%)
- Evaluated the model with **confusion matrix**, **classification report**, and **prediction confidence visualizations**
- Saved the trained model as `cnn_100_epochs.h5` for reuse and deployment

---

## Tech Stack

- **Python 3**
- **TensorFlow / Keras** — model building and training
- **NumPy / Pandas** — data handling
- **Matplotlib** — visualization
- **scikit-learn** — confusion matrix and classification report

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/neilsharma/cifar10-cnn-image-recognition.git
cd cifar10-cnn-image-recognition
```

### 2. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

### 3. Run the notebook

```bash
jupyter notebook Neil_Sharma_Project_Image_Recognition_Using_CNN_.ipynb
```

The CIFAR-10 dataset downloads automatically via `keras.datasets.cifar10`.

---

## Project Structure

```
cifar10-cnn-image-recognition/
├── Neil_Sharma_Project_Image_Recognition_Using_CNN_.ipynb   # Full notebook
├── cnn_100_epochs.h5                                         # Saved model (after training)
└── README.md
```

---

## Author

**Neil Sharma**  
B.Tech Computer Engineering — Maharaja Agrasen Institute of Technology (MAIT), New Delhi  
AI/ML Researcher | DRDO SSPL | India AI Impact Summit 2026

---

## License

This project is open-source under the [MIT License](LICENSE).
