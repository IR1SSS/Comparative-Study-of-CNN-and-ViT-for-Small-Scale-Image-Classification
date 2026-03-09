"""
Training module for model training with various configurations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import time
from typing import Dict, Tuple, Optional
from tqdm import tqdm

from data import MixUp, CutMix


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logprobs = torch.nn.functional.log_softmax(pred, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: dict,
        use_mixup: bool = False,
        use_cutmix: bool = False,
        use_label_smoothing: bool = False,
        logger: Optional[object] = None
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.logger = logger
        
        self.use_mixup = use_mixup
        self.use_cutmix = use_cutmix
        self.use_label_smoothing = use_label_smoothing
        
        if use_mixup:
            self.mixer = MixUp(alpha=config['augmentation']['mixup_alpha'])
        elif use_cutmix:
            self.mixer = CutMix(alpha=config['augmentation']['cutmix_alpha'])
        else:
            self.mixer = None
        
        if use_label_smoothing:
            self.criterion = LabelSmoothingCrossEntropy(smoothing=config['training']['label_smoothing'])
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['epochs'],
            eta_min=1e-6
        )
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epoch_times': []
        }
        
        self.best_val_acc = 0.0
    
    def train_epoch(self, train_loader: DataLoader):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            if self.mixer is not None:
                inputs, targets_a, targets_b, lam = self.mixer(inputs, targets)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                
                loss = lam * self.criterion(outputs, targets_a) + (1 - lam) * self.criterion(outputs, targets_b)
            else:
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            
            if self.mixer is not None:
                correct += (lam * predicted.eq(targets_a).sum().float() + 
                           (1 - lam) * predicted.eq(targets_b).sum().float()).item()
            else:
                correct += predicted.eq(targets).sum().item()
            
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        val_loss = running_loss / len(val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        checkpoint_path: Optional[str] = None
    ):
        self.log("Starting training...")
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            train_loss, train_acc = self.train_epoch(train_loader)
            
            val_loss, val_acc = self.validate(val_loader)
            
            epoch_time = time.time() - epoch_start
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_times'].append(epoch_time)
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path, epoch, val_acc)
            
            self.scheduler.step()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.log(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                f"LR: {current_lr:.6f} | Time: {epoch_time:.2f}s"
            )
        
        total_time = time.time() - start_time
        self.log(f"Training completed in {total_time:.2f}s")
        self.log(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        
        return self.history
    
    def save_checkpoint(self, path: str, epoch: int, val_acc: float):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc
        }
        torch.save(checkpoint, path)
        self.log(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        self.log(f"Checkpoint loaded: {path}")
    
    def log(self, message: str):
        if self.logger:
            self.logger.info(message)
        else:
            print(message)
