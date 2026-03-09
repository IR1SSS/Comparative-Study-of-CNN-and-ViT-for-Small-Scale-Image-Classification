# CV-ViT Experiment

A PyTorch research project comparing CNN (ResNet18) and Vision Transformer performance on CIFAR-10.

## Project Structure

```
cv-vit-experiment/
├── configs/
│   └── config.yaml
├── data/
│   └── __init__.py
├── models/
│   └── __init__.py
├── training/
│   └── __init__.py
├── evaluation/
│   └── __init__.py
├── visualization/
│   └── __init__.py
├── experiments/
│   └── __init__.py
├── utils/
│   └── __init__.py
├── results/
├── plots/
├── checkpoints/
├── logs/
├── main.py
└── requirements.txt
```

## Experiments

| # | Model | Augmentation | Regularization |
|---|-------|--------------|----------------|
| 1 | ResNet18 | - | - |
| 2 | ViT | - | - |
| 3 | ViT | RandomCrop, Flip, MixUp | - |
| 4 | ViT | RandomCrop, Flip, MixUp | Dropout, Weight Decay, Label Smoothing |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Output

- **CSV**: `results/experiment_results.csv`
- **Plots**: `plots/`
- **Checkpoints**: `checkpoints/`

## Configuration

Edit `configs/config.yaml` to modify hyperparameters.
