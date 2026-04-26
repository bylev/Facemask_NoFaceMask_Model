#Librerías
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

#Cargar datos
dataset_dir = "dataset/data/"

train_ds = tf.keras.utils.image_dataset_from_directory(dataset_dir, image_size=(224,224), validation_split=0.2, subset="training", seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(dataset_dir, image_size=(224,224), validation_split=0.2, subset="validation", seed=42)

#Normalizar pixeles

train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

#Construir el modelo 

base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224) + (3,), include_top=False, weights='imagenet')
base_model.trainable = False


model = keras.Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

#Compilar modelo 

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

#Entrenar el modelo

history = model.fit(train_ds, epochs=10, validation_data=val_ds)

#Guardar el modelo

model.save('model.h5')
