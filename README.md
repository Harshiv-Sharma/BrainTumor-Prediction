# Brain Tumor Prediction Using Keras

A 4-class brain tumor MRI image classification project implemented in Keras/TensorFlow using a custom Convolutional Neural Network (CNN) in Google Colab.

## Repository Contents

- [`BrainTumor_Prediction_Using_Keras.ipynb`](BrainTumor_Prediction_Using_Keras.ipynb) — End-to-end notebook covering dataset download via Kaggle API, train/validation/test splitting, image preprocessing and augmentation, CNN model definition, and training.

## Dataset

This project uses the Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (`masoudnickparvar/brain-tumor-mri-dataset`, CC0-1.0 license).

In the notebook, only the extracted `/content/Training` directory is split per class using a **70% / 15% / 15%** ratio (the original `/content/Testing` folder is left untouched):

| Split | Directory (Colab) | Images | Classes |
| --- | --- | ---: | ---: |
| Train | `/content/train_data` | 3,996 | 4 |
| Validation | `/content/validation_data` | 861 | 4 |
| Test | `/content/test_data` | 855 | 4 |

## Preprocessing & Data Augmentation

Images are loaded with `keras.preprocessing.image.ImageDataGenerator` (`target_size=(250, 250)`, `batch_size=50`, `class_mode='categorical'`):

- **Training generator:** Pixel rescaling (`1./255`), `zoom_range=0.2`, `horizontal_flip=True`, and `shear_range=0.2`
- **Validation & Test generators:** Pixel rescaling (`1./255`)

Sample batches from each split are visualized using Matplotlib prior to training.

## Model Architecture

A `Sequential` CNN with three convolutional blocks followed by a fully connected classification head:

1. **Input:** `(250, 250, 3)` RGB image
2. **Conv Block 1 (`conv_1` / `batch_1` / `pool_1`):** `Conv2D(128, (2, 2), strides=(2, 2), activation='relu')` → `BatchNormalization` → `MaxPooling2D((2, 2), strides=(2, 2))`
3. **Conv Block 2 (`conv_2` / `batch_2` / `pool_2`):** `Conv2D(128, (2, 2), strides=(2, 2), activation='relu')` → `BatchNormalization` → `MaxPooling2D((2, 2), strides=(2, 2))`
4. **Conv Block 3 (`conv_3` / `batch_3` / `pool_3`):** `Conv2D(128, (2, 2), strides=(2, 2), activation='relu')` → `BatchNormalization` → `MaxPooling2D((2, 2), strides=(2, 2))`
5. **Classifier Head:**
   - `Flatten()`
   - `Dense(256, activation='relu')` (`dense_1`) → `Dropout(0.2)` (`dropout_1`)
   - `Dense(128, activation='relu')` (`dense_2`) → `Dropout(0.2)` (`dropout_2`)
   - `Dense(4, activation='softmax')` (`output_layer`)

### Training Setup

- **Optimizer:** `rmsprop`
- **Loss:** `categorical_crossentropy`
- **Metrics:** `accuracy`
- **Epochs:** `20`

## Observed Training Results

Across the 20 logged epochs in [`BrainTumor_Prediction_Using_Keras.ipynb`](BrainTumor_Prediction_Using_Keras.ipynb):

- **Final Epoch (20/20):** `loss: 0.1446`, `accuracy: 0.9497`, `val_loss: 0.4791`, `val_accuracy: 0.8722`
- **Peak Logged Validation Accuracy (Epoch 5/20):** `val_accuracy: 0.9071` (`val_loss: 0.3226`)

> **Note:** Evaluation on `test_generator`, training/validation curve plots, and saving the trained model are not yet implemented (the last two notebook cells are currently empty).

## Getting Started

1. **Open in Google Colab** (recommended, as the notebook uses `/content/...` paths and `!kaggle` shell commands).
2. **Provide Kaggle API credentials:** Upload your `kaggle.json` file to the Colab working directory so the notebook can copy it to `~/.kaggle/`.
3. **Run all cells** to download and extract the dataset, split `/content/Training`, visualize samples, and train the CNN.

### Dependencies

- `tensorflow` / `keras`
- `numpy`
- `matplotlib`
- `kaggle`

> If running locally instead of Colab, update `/content/...` paths in the notebook to match your local directory structure.
