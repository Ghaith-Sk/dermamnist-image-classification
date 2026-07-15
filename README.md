# DermaMNIST Image Classification

**CS-233 — Introduction to Machine Learning | EPFL**

Deep learning models built with PyTorch to classify dermoscopic skin lesion images into seven diagnostic categories, comparing a fully-connected network against a convolutional architecture.

## Overview

This project implements and evaluates two neural network architectures — a Multilayer Perceptron (MLP) and a Convolutional Neural Network (CNN) — to classify dermoscopic images from the **DermaMNIST** dataset into 7 diagnostic categories. The dataset contains 9,012 RGB images (28×28×3), split into 7,007 training and 2,005 test samples. Evaluation was based on classification accuracy and macro F1-score, chosen specifically to better reflect performance on this class-imbalanced medical dataset.

## Methods

### Multilayer Perceptron (MLP)
- Fully connected network taking flattened 28×28×3 image vectors as input
- Three hidden layers (512 → 256 → 128 units), each with batch normalization, ReLU activation, and dropout (rate 0.5)
- Final layer projects to the 7 diagnostic classes
- Trained with AdamW (weight_decay = 1e-4), CrossEntropy loss, learning rate 3e-4, batch size 64
- Discards spatial relationships in the image, limiting its ceiling on visual tasks

### Convolutional Neural Network (CNN)
- Takes raw (3, 28, 28) RGB images as input
- Two convolutional layers (16 and 32 filters, 3×3 kernel, padding 1), each followed by batch normalization, ReLU, and 2×2 max pooling
- Flattened feature maps pass through a dense layer (128 units, dropout 0.5) before the final classification layer
- Also trained with AdamW and CrossEntropy loss
- Leverages spatial structure in the image for stronger generalization

## Results

| Method | Train Accuracy | Test Accuracy | Train F1 | Test F1 |
|---|---|---|---|---|
| MLP | 91.80% | 74.41% | 0.783 | 0.457 |
| CNN | 97.95% | 73.72% | 0.967 | 0.487 |

**Key findings:**
- Initial models plateaued around 66% validation accuracy with poor generalization; increasing training iterations to 100 and tuning the learning rate to 1e-3 raised validation accuracy to 74.4% and macro F1 to 0.457.
- **Confusion matrix analysis:** the CNN produces more confident, accurate predictions with stronger diagonal concentration — e.g. 51/54 correct on class 3 vs. 44 for the MLP. The MLP shows more dispersed errors between visually similar classes (e.g. 2 and 4), consistent with its lack of spatial awareness.
- **Loss curves:** the CNN converges faster with smoother, lower training and validation loss. The MLP's validation loss is noisier and decreases more slowly, indicating a higher risk of overfitting.
- **Overall:** the CNN offers the better performance/reliability trade-off — despite a higher computational cost during training, its superior generalization and class-wise balance make it the preferred model for this task.

## Tech Stack

- Python
- PyTorch
- Matplotlib (loss curves, confusion matrices, performance comparisons)

## Authors

- Ghaith Skhiri
- Adem Ben Hamdene
- Mohamed Amine Hafaidhia

*Milestone 2 — CS-233, EPFL. This repository presents coursework completed as part of the official course submission.*
