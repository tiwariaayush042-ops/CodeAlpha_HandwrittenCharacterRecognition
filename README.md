# Handwritten Character Recognition using CNN

## Project overview
This project recognizes handwritten digits (0–9) from grayscale images using a Convolutional Neural Network (CNN). It uses the MNIST dataset provided by TensorFlow/Keras.

## Objective
Train an image-classification model, evaluate it on held-out test images, and demonstrate predictions.

## Dataset
MNIST contains 28×28 grayscale digit images and their labels (0–9). TensorFlow downloads the dataset automatically the first time the program runs.

## Technologies
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## How it works
1. Load MNIST training and test sets.
2. Normalize pixel values from 0–255 to 0–1.
3. Add a channel dimension for grayscale images.
4. Build a CNN with convolution, pooling, flattening and dense layers.
5. Train for a few epochs.
6. Evaluate on test images.
7. Save the trained model and a prediction example.

## Run
```bash
python -m pip install -r requirements.txt
python train_model.py
```

The script saves:
- `mnist_cnn.keras` — trained model
- `sample_prediction.png` — example prediction visualization

## Results
After running, record the actual test accuracy printed by your run here. Do not enter a made-up result.

## Limitations
The model is trained on MNIST's small, centered digit images. It may not work well on photos or unusual handwriting without additional preprocessing and testing.

## Author
Add your name and internship details here.
