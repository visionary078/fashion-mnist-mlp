# Fashion-MNIST MLP (PyTorch)

Homework: following the class demo `mlp-mnist-demo.ipynb`, train an MLP to recognize **Fashion-MNIST**.

## Dataset

- Kaggle: [zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
- 60,000 training images + 10,000 test images, 28x28 grayscale, 10 classes:
  T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- The raw IDX files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) are read directly with `struct.unpack`, exactly as in the class demo.
- The notebook works both on Kaggle (`/kaggle/input/fashionmnist` or `/kaggle/input/datasets/zalando-research/fashionmnist`) and locally. Locally, if the data is missing, it is downloaded automatically with `torchvision.datasets.FashionMNIST('./data', download=True)`.

## Model

```
MLP(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (fc1): Linear(in_features=784, out_features=256)
  (relu): ReLU()
  (fc2): Linear(in_features=256, out_features=128)
  (fc3): Linear(in_features=128, out_features=10)
)
```

- Parameters: 235,146
- Loss: CrossEntropyLoss
- Optimizer: Adam, learning rate 0.001
- Batch size: 64, epochs: 15, seed: 42
- Pixels normalized to [0, 1]

## Results (CPU, PyTorch 2.16.0+cpu)

| Metric | Value |
|---|---|
| Final train accuracy | 92.87% |
| **Test accuracy** | **88.60%** |
| Test loss | 0.3561 |
| Training time | 29.23 s |
| Misclassified test samples | 1,140 / 10,000 |
| Reloaded model accuracy | 88.60% (matches) |

## Files

- `mlp-fashion-mnist.ipynb` — training notebook (executed, with all outputs and plots)
- `mlp_fashion_mnist.pth` — trained model weights (`mlp.state_dict()`)

## How to run

```bash
pip install torch torchvision matplotlib numpy jupyter nbconvert
jupyter nbconvert --to notebook --execute --inplace mlp-fashion-mnist.ipynb
```

Load the saved model:

```python
model = MLP()
model.load_state_dict(torch.load('mlp_fashion_mnist.pth', weights_only=True))
model.eval()
```
