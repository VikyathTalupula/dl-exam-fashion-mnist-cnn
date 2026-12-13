# Deep Learning Exam: Fashion-MNIST Image Classification with a CNN

My Deep Learning exam notebook: building, training and evaluating a **Convolutional Neural Network** that
classifies 28×28 grayscale clothing images into 10 categories (T-shirt, trouser, pullover, dress, coat, sandal,
shirt, sneaker, bag, ankle boot).

## What's in the notebook
| Question | Task |
|---|---|
| Q1 | Load Fashion-MNIST (60,000 train / 10,000 test), show sample images, scale pixels to [0, 1], reshape to (28, 28, 1), one-hot encode labels |
| Q2 | Build a CNN + ANN with Keras `Sequential` |
| Q3 | Compile (Adam, lr = 0.001, categorical cross-entropy) and train with **EarlyStopping** and **ReduceLROnPlateau** |
| Q4 | Evaluate on the test set; plot training vs validation accuracy and loss |
| Q5 | Confusion matrix heatmap and classification report |
| Q6 | Visualize 10 random predictions (green = correct, red = wrong) and summarize |

## Architecture
3 conv blocks: **Conv2D (32 → 64 → 128 filters, 3×3, ReLU) → BatchNormalization → MaxPooling 2×2**,
then **Flatten → Dense(256) → Dropout(0.4) → Dense(128) → Dropout(0.3) → Dense(10, softmax)**.

## Results
- **Test accuracy: 89.5%** (test loss 0.316)
- Training stopped early at epoch 13; best validation accuracy ≈ 90.3%
- Easiest classes: trouser, sandal and bag (F1 0.98), then sneaker and ankle boot (F1 0.96)
- Hardest class: **shirt** (F1 ≈ 0.70), which is often confused with T-shirt, pullover and coat because their shapes look alike at 28×28
- Training accuracy keeps rising after ~epoch 6 while validation flattens, so there is some overfitting, which the callbacks limit

## Tools
Python · TensorFlow / Keras · NumPy · pandas · matplotlib · seaborn · scikit-learn

## Author
**T S S V Vikyath**
