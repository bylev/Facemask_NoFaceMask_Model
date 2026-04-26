import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = tf.keras.models.load_model("model.h5")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()

    img = cv2.resize(frame, (224, 224))
    img = preprocess_input(img.astype("float32"))
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    # 0 = Mask, 1 = No Mask
    if prediction[0][0] < 0.5:
        label = "Mask"
        color = (0, 255, 0)
    else:
        label = "No Mask"
        color = (0, 0, 255)
    
    cv2.putText(display, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Frame", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
