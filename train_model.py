import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load the MNIST dataset.
# x contains images; y contains the correct digit labels.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# 2. Normalize pixel values. Original pixels are 0 to 255.
# Dividing by 255 makes them values between 0 and 1.
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. CNN expects a channel dimension: height, width, channels.
# MNIST is grayscale, so the channel count is 1.
x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

# 4. Build a small CNN.
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# 5. Configure training.
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 6. Train using training data; use part of it for validation.
model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

# 7. Evaluate on separate test images.
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# 8. Save the model so it can be reused without retraining.
model.save("mnist_cnn.keras")
print("Saved model as mnist_cnn.keras")

# 9. Predict one test image and save a picture of the result.
sample_index = 0
image = x_test[sample_index]
probabilities = model.predict(image[np.newaxis, ...], verbose=0)[0]
predicted_digit = int(np.argmax(probabilities))
actual_digit = int(y_test[sample_index])

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Predicted: {predicted_digit} | Actual: {actual_digit}")
plt.axis("off")
plt.tight_layout()
plt.savefig("sample_prediction.png")
plt.show()

print("Saved example image as sample_prediction.png")
