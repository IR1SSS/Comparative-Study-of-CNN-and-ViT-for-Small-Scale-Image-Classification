""" Utility module for CV-ViT Experiment. Contains functions for reproducibility, logging, and common utilities. """
import os, random, logging, yaml, json, torch, numpy as np
from datetime import datetime
from pathlib import Path

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_device(config: dict) -> torch.device:
    if config['device']['use_cuda'] and torch.cuda.is_available():
        device_id = config['device']['device_id']
        device = torch.device(f'cuda:{device_id}')
        print(f"Using device: {device} ({torch.cuda.get_device_name(device_id)})")
    else:
        device = torch.device('cpu')
        print("Using device: CPU")
    return device

def create_experiment_dir(config: dict, exp_name: str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(config['experiment']['results_dir']) / f"{exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(config['experiment']['checkpoint_dir']) / f"{exp_name}_{timestamp}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Experiment directory: {exp_dir}")
    return exp_dir, ckpt_dir

def setup_logger(name: str, log_dir: str, exp_name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"{exp_name}_{timestamp}.log"
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def log_experiment_results(results: dict, exp_dir: Path):
    results_file = exp_dir / "results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {results_file}")

def get_cifar10_labels() -> list:
    return ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
