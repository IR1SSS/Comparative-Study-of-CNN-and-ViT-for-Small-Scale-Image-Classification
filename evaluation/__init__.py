"""Evaluation module for model evaluation and metrics computation."""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import time
from typing import Dict, List
from tqdm import tqdm


class Evaluator:
    def __init__(self, model, device, class_names):
        self.model = model
        self.device = device
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    @torch.no_grad()
    def evaluate(self, test_loader):
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        for inputs, targets in tqdm(test_loader, desc="Evaluating"):
            inputs = inputs.to(self.device)
            
            outputs = self.model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = 100.0 * np.mean(all_preds == all_labels)
        
        cm = confusion_matrix(all_labels, all_preds)
        
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        
        report = classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            output_dict=True
        )
        
        results = {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'per_class_accuracy': per_class_acc,
            'classification_report': report,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        return results
    
    @torch.no_grad()
    def get_failure_cases(self, test_loader, num_cases=16):
        self.model.eval()
        
        misclassified_images = []
        misclassified_labels = []
        misclassified_preds = []
        misclassified_probs = []
        
        dataset = test_loader.dataset
        original_images = []
        
        for idx in range(len(dataset)):
            img, label = dataset[idx]
            original_images.append(img)
        
        for batch_idx, (inputs, targets) in enumerate(tqdm(test_loader, desc="Finding failures")):
            inputs = inputs.to(self.device)
            
            outputs = self.model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            for i in range(inputs.size(0)):
                global_idx = batch_idx * test_loader.batch_size + i
                
                if predicted[i].item() != targets[i].item():
                    if len(misclassified_images) < num_cases:
                        misclassified_images.append(original_images[global_idx].numpy())
                        misclassified_labels.append(targets[i].item())
                        misclassified_preds.append(predicted[i].item())
                        misclassified_probs.append(probs[i].cpu().numpy())
        
        if len(misclassified_images) > 0:
            misclassified_images = np.array(misclassified_images)
            misclassified_labels = np.array(misclassified_labels)
            misclassified_preds = np.array(misclassified_preds)
            misclassified_probs = np.array(misclassified_probs)
        
        return misclassified_images, misclassified_labels, misclassified_preds, misclassified_probs


def print_evaluation_results(results):
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"\nOverall Accuracy: {results['accuracy']:.2f}%")
    
    print("\nPer-Class Accuracy:")
    for i, acc in enumerate(results['per_class_accuracy']):
        print(f"  {results['classification_report']['target_names'][i]}: {acc*100:.2f}%")
    
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    print("\n" + "="*50)
