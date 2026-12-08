import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

MODEL_PATH = "mnist_cnn.keras"

# This simple demo predicts one image from MNIST's test set.
# It is a safe, reproducible way to test the saved model.
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0
x_test = x_test[..., np.newaxis]

model = tf.keras.models.load_model(MODEL_PATH)

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if not 0 <= index < len(x_test):
    raise ValueError("Choose an index between 0 and 9999.")

image = x_test[index]
prediction = model.predict(image[np.newaxis, ...], verbose=0)[0]
digit = int(np.argmax(prediction))

print("Predicted digit:", digit)
print("Actual digit:", int(y_test[index]))
print("Confidence for predicted class:", f"{prediction[digit] * 100:.2f}%")

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Predicted: {digit} | Actual: {int(y_test[index])}")
plt.axis("off")
plt.show()
