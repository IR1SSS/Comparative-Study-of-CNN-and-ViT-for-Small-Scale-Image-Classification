"""Visualization module for plotting training curves, confusion matrices, and failure cases."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import json


def plot_training_curves(history, save_path=None, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(cm, class_names, save_path=None, show=True, normalize=True):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(12, 10))
    
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''), fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_failure_cases(images, labels, predictions, probabilities, class_names, mean, std, num_cases=16, save_path=None, show=True):
    if len(images) == 0:
        print("No failure cases to display")
        return
    
    num_cases = min(num_cases, len(images))
    rows = int(np.ceil(num_cases / 4))
    cols = min(4, num_cases)
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    axes = axes.flatten()
    
    def denormalize(img, mean, std):
        img = img.copy()
        for i in range(3):
            img[i] = img[i] * std[i] + mean[i]
        return np.clip(img, 0, 1)
    
    for idx in range(num_cases):
        ax = axes[idx]
        
        img = images[idx]
        if img.shape[0] == 3:
            img = img.transpose(1, 2, 0)
        
        img = denormalize(img, mean, std)
        
        ax.imshow(img)
        
        true_label = class_names[labels[idx]]
        pred_label = class_names[predictions[idx]]
        confidence = np.max(probabilities[idx])
        
        color = 'red' if true_label != pred_label else 'green'
        ax.set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}', color=color, fontsize=10)
        ax.axis('off')
    
    for idx in range(num_cases, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Misclassified Images (Failure Cases)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Failure cases saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_per_class_accuracy(per_class_acc, class_names, save_path=None, show=True):
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(class_names))
    bars = plt.bar(x, per_class_acc * 100, color='steelblue', alpha=0.8)
    
    for bar, acc in zip(bars, per_class_acc):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1, f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.xticks(x, class_names, rotation=45, ha='right')
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Per-class accuracy saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_experiment_comparison(results_dict, save_path=None, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    exp_names = list(results_dict.keys())
    val_accs = [results['val_accuracy'] for results in results_dict.values()]
    train_times = [results['train_time'] / 60 for results in results_dict.values()]
    
    bars1 = axes[0].bar(exp_names, val_accs, color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Experiment', fontsize=12)
    axes[0].set_ylabel('Validation Accuracy (%)', fontsize=12)
    axes[0].set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylim(0, 100)
    
    for bar, acc in zip(bars1, val_accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    bars2 = axes[1].bar(exp_names, train_times, color='coral', alpha=0.8)
    axes[1].set_xlabel('Experiment', fontsize=12)
    axes[1].set_ylabel('Training Time (minutes)', fontsize=12)
    axes[1].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    
    for bar, t in zip(bars2, train_times):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f'{t:.1f}m', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Experiment comparison saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_results_to_json(results, save_path):
    results_json = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            results_json[key] = value.tolist()
        elif isinstance(value, dict):
            results_json[key] = value
        else:
            results_json[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(results_json, f, indent=4)
    
    print(f"Results saved to {save_path}")
