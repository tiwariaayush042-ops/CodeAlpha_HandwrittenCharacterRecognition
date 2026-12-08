# Project 1 — Handwritten Character Recognition: Explanation

## The goal
Recognize a digit in a small image. The model chooses one of ten labels: 0, 1, 2, ..., 9.

## What the data looks like
- One image is 28 pixels high and 28 pixels wide.
- Every pixel is a number representing brightness.
- `x_train` is the image collection.
- `y_train` is the correct digit for each training image.

## Code sections
1. **Import libraries:** TensorFlow builds and trains the neural network; NumPy handles arrays; Matplotlib displays images.
2. **Load MNIST:** TensorFlow provides the dataset.
3. **Normalize:** `pixel / 255.0` changes pixel values from 0–255 to 0–1.
4. **Add channel:** `[..., np.newaxis]` changes shape from `(number, 28, 28)` to `(number, 28, 28, 1)`. The final `1` means grayscale.
5. **Build CNN:** `Conv2D` learns image patterns; `MaxPooling2D` reduces spatial size; `Flatten` makes a one-dimensional feature list; `Dense` layers classify.
6. **Compile:** `adam` updates weights; `sparse_categorical_crossentropy` compares predicted class probabilities with integer labels; accuracy is tracked.
7. **Fit:** the model learns from training examples. Validation data is used to observe performance during training.
8. **Evaluate:** the test set estimates performance on unseen MNIST examples.
9. **Save:** the `.keras` file stores the trained model.
10. **Predict:** `model.predict` gives 10 class scores; `argmax` returns the index of the largest score.

## Explain it in an interview/video
"I used the MNIST dataset containing 28×28 grayscale handwritten digit images. I normalized the pixels, trained a CNN with convolution and pooling layers, and used dense layers to classify digits from 0 to 9. I evaluated it on a separate test set and saved the trained model. The project demonstrates image preprocessing, CNN training and classification."

## Questions you should be able to answer
- What is MNIST?
- Why normalize pixel values?
- Why use CNN for images?
- What does a convolution layer learn?
- Why separate training and test data?
- What does accuracy mean?
- Why does the final layer have 10 neurons?
- What does softmax do?

## Limitations
The training data uses small centered digits. A photo of a digit on paper may need cropping, grayscale conversion, resizing, centering and inversion/normalization before prediction.
