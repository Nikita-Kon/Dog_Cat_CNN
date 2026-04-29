# Dog vs Cat CNN

A convolutional neural network built from scratch in PyTorch to classify images as dogs or cats.

**Test accuracy: 80.25%**

---

## Model architecture

3-block CNN with progressively increasing channels:

```
Input (3 × 128 × 128)
  → Conv2d(3→32)  + BatchNorm + ReLU + MaxPool   →  32 × 64 × 64
  → Conv2d(32→64) + BatchNorm + ReLU + MaxPool   →  64 × 32 × 32
  → Conv2d(64→128)+ BatchNorm + ReLU + MaxPool   → 128 × 16 × 16
  → AdaptiveAvgPool2d(1,1)                        → 128 × 1  × 1
  → Flatten → Linear(128, 2)
  → Output: [cat_score, dog_score]
```

---
## Data
Kaggle dataset - [Dog vs Cats](https://www.kaggle.com/c/dogs-vs-cats)

## Installation

```bash
git clone https://github.com/Nikita-Kon/Dog_Cat_CNN.git
cd Dog_Cat_CNN
pip install torch torchvision matplotlib scikit-learn seaborn
```
---

Training config (edit in `main_model.py`):

```python
BATCH_SIZE = 32
LR         = 1e-3
NUM_EPOCHS = 30
IMG_SIZE   = 128
```

The best model weights are saved automatically to `data/best.pth` via early stopping.

---

## Inference

Run on a single image:

```bash
python inference.py
```

Or use the functions directly:

```python
from inference import predict

label, prob = predict('path/to/image.jpg')
print(f'{label}: {prob:.1%}')
```

---

## Results

| Metric | Value |
|---|---|
| Test loss | 0.4354 |
| Test accuracy | **80.25%** |
| Best val accuracy | 78.48% (epoch 25) |

Training stopped at epoch 29 due to overfitting (val loss rising from epoch 26).
