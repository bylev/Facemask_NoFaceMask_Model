

# Real-Time Face Mask Detection 😷
A binary classification model that detects whether a person is wearing a face mask or not, using the webcam in real time.
## Description
The project trains a convolutional neural network based on **MobileNetV2** (transfer learning using ImageNet weights) to classify images into two categories:
- `with_mask` — person wearing a face mask
- `without_mask` — person not wearing a face mask
Once trained, the model is used in real time to capture frames from the webcam, classify each frame and display the label `Mask` (green) or `No Mask` (red) on screen.
## Dataset
| Class | Images |
|-------|----------|
| with_mask | 3,725 |
| without_mask | 3,828 |
| **Total** | **7,553** |
The images are automatically split 80/20 for training and validation.
## Model architecture
```
MobileNetV2 (frozen base, weights=imagenet)
    └── GlobalAveragePooling2D
    └── Dense(128, relu)
    └── Dense(1, sigmoid)
```
- Optimizer: Adam  
- Loss function: Binary Crossentropy  
- Epochs: 10
## Project structure
```
Facemask_NoFaceMask_Model/
├── dataset/
│   └── data/
│       ├── with_mask/
│       └── without_mask/
├── train_model.py       # Model training and saving
├── detect_realtime.py   # Real-time detection with webcam
└── model.h5             # Trained model
```


## Requirements
```bash
pip install tensorflow opencv-python numpy matplotlib
```
> Python 3.10–3.12 and TensorFlow 2.x are recommended.
## Usage
### 1. Train the model
Ensure you have the images in `dataset/data/with_mask/` and `dataset/data/without_mask/`, then run:
```bash
python train_model.py
```
This generates the `model.h5` file upon completion.
### 2. Real-time detection
```bash
python detect_realtime.py
```
The webcam will open. Press `q` to exit.
## Technologies
- Python 3
- TensorFlow / Keras
- OpenCV
- MobileNetV2 (transfer learning)

----

# Detección de Cubrebocas en Tiempo Real 😷

Modelo de clasificación binaria que detecta si una persona usa cubrebocas o no, usando la cámara web en tiempo real.

## Descripción

El proyecto entrena una red neuronal convolucional basada en **MobileNetV2** (transfer learning con pesos de ImageNet) para clasificar imágenes en dos categorías:

- `with_mask` — persona con cubrebocas
- `without_mask` — persona sin cubrebocas

Una vez entrenado, el modelo se usa en tiempo real capturando frames de la webcam, clasificando cada frame y mostrando la etiqueta `Mask` (verde) o `No Mask` (rojo) en pantalla.

## Dataset

| Clase | Imágenes |
|-------|----------|
| with_mask | 3,725 |
| without_mask | 3,828 |
| **Total** | **7,553** |

Las imágenes se dividen automáticamente 80/20 para entrenamiento y validación.

## Arquitectura del modelo

```
MobileNetV2 (base congelada, weights=imagenet)
    └── GlobalAveragePooling2D
    └── Dense(128, relu)
    └── Dense(1, sigmoid)
```

- Optimizador: Adam  
- Función de pérdida: Binary Crossentropy  
- Épocas: 10

## Estructura del proyecto

```
Facemask_NoFaceMask_Model/
├── dataset/
│   └── data/
│       ├── with_mask/
│       └── without_mask/
├── train_model.py       # Entrenamiento y guardado del modelo
├── detect_realtime.py   # Detección en tiempo real con webcam
└── model.h5             # Modelo entrenado
```

## Requisitos

```bash
pip install tensorflow opencv-python numpy matplotlib
```

> Se recomienda Python 3.10–3.12 y TensorFlow 2.x.

## Uso

### 1. Entrenar el modelo

Asegúrate de tener las imágenes en `dataset/data/with_mask/` y `dataset/data/without_mask/`, luego ejecuta:

```bash
python train_model.py
```

Esto genera el archivo `model.h5` al terminar.

### 2. Detección en tiempo real

```bash
python detect_realtime.py
```

Se abrirá la cámara web. Presiona `q` para salir.

## Tecnologías

- Python 3
- TensorFlow / Keras
- OpenCV
- MobileNetV2 (transfer learning)


| Feature | Tools / Specs |
|---|---|
| **OS used** | ![Arch Linux](https://img.shields.io/badge/Arch%20Linux-1793D1.svg?style=for-the-badge&logo=Arch-Linux&logoColor=white) |
| **Dataset** | ![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF.svg?style=for-the-badge&logo=Kaggle&logoColor=white) |
| **Language** | ![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=for-the-badge&logo=Python&logoColor=white) |
| **Framework** | ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-FF6F00.svg?style=for-the-badge&logo=Keras&logoColor=white) |
| **Library** | ![OpenCV](https://img.shields.io/badge/OpenCV-20BEFF.svg?style=for-the-badge&logo=OpenCV&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-777BB4.svg?style=for-the-badge&logo=NumPy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-20BEFF.svg?style=for-the-badge&logo=Matplotlib&logoColor=white) |
| **Model** | ![MobileNetV2](https://img.shields.io/badge/MobileNetV2-FF6F00.svg?style=for-the-badge&logo=MobileNetV2&logoColor=white) |
| **Accuracy** | ![Accuracy](https://img.shields.io/badge/Accuracy-95%25-20BEFF.svg?style=for-the-badge&logo=Accuracy&logoColor=white) |
