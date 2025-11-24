# ASL Alphabet Detection using Deep Learning

A deep learning project to classify American Sign Language alphabet signs with 99% accuracy.

## Project Overview

This project implements a Convolutional Neural Network (CNN) to recognize American Sign Language (ASL) alphabet gestures from images. The goal is to help bridge the communication gap between ASL users and non-users by providing a powerful classification model.

The model demonstrates high performance in recognizing 29 distinct signs across the ASL alphabet.

## Dataset

- **Source**: [American Sign Language Alphabet Dataset on Kaggle](https://www.kaggle.com/datasets/debashishsau/aslamerican-sign-language-aplhabet-dataset)
- **Content**: 87,000 images representing 26 letters (A-Z) and 3 additional signs (SPACE, DELETE, NOTHING)
- **Format**: Color images preprocessed to 28x28 grayscale
- **Split**: 80/20 train-test division with reproducible random seed

## Installation & Usage

### Prerequisites
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow opencv-python
```

### Setup
1. Clone this repository
2. Download the dataset from the Kaggle link above
3. Extract the dataset folders into an `archive` directory
4. Run: `jupyter notebook asl_alphabet_detection.ipynb`
5. Execute cells sequentially to train and evaluate the model

## Model Architecture & Results

### Architecture
- **Conv Layers**: Two blocks with 32 and 64 filters respectively
- **Regularization**: MaxPooling and Dropout layers (0.25, 0.5)
- **Dense Layers**: 128 units with final softmax output (29 classes)
- **Optimizer**: RMSprop with epsilon=1e-08

### Performance
- **Test Accuracy**: 99%
- **Precision/Recall**: 0.99 macro-averaged on test set
- **Training Time**: ~8 minutes per epoch (5 epochs total)

## Features

- Comprehensive exploratory data analysis (EDA)
- Custom CNN architecture optimized for ASL recognition
- Data preprocessing and normalization pipeline
- Training progress visualization
- Detailed performance evaluation with confusion matrix
- Error analysis with misclassified examples