"""Main experiment runner for CV-ViT Experiment."""

import os
import sys
import time
import json
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils import load_config, set_seed, get_device, setup_logger, count_parameters, get_cifar10_labels
from models import create_model
from data import get_dataloaders, MixUp, CutMix
from training import Trainer, LabelSmoothingCrossEntropy
from evaluation import Evaluator
from visualization import plot_training_curves, plot_confusion_matrix, plot_failure_cases, plot_per_class_accuracy


class ExperimentRunner:
    """Runner for automatic execution of all experiments."""
    
    def __init__(self, config_path='configs/config.yaml'):
        self.config = load_config(config_path)
        self.base_dir = project_root
        
        # Create output directories
        self.results_dir = self.base_dir / 'results'
        self.plots_dir = self.base_dir / 'plots'
        self.checkpoints_dir = self.base_dir / 'checkpoints'
        
        for d in [self.results_dir, self.plots_dir, self.checkpoints_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        self.class_names = get_cifar10_labels()
        self.results = []
        
    def run_single_experiment(self, exp_config):
        """Run a single experiment."""
        exp_name = exp_config['name']
        model_type = exp_config['model_type']
        use_aug = exp_config.get('use_augmentation', False)
        use_mixup = exp_config.get('use_mixup', False)
        use_cutmix = exp_config.get('use_cutmix', False)
        use_reg = exp_config.get('use_regularization', False)
        use_ls = exp_config.get('use_label_smoothing', False)
        
        print("\n" + "="*70)
        print(f"EXPERIMENT: {exp_name}")
        print("="*70)
        
        # Set seed
        set_seed(self.config['experiment']['seed'])
        
        # Device
        device = get_device(self.config)
        
        # Create experiment directory
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        exp_dir = self.results_dir / f"{exp_name}_{timestamp}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        ckpt_dir = self.checkpoints_dir / f"{exp_name}_{timestamp}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        # Logger
        logger = setup_logger(exp_name, str(self.base_dir / 'logs'), exp_name)
        
        logger.info(f"Starting experiment: {exp_name}")
        
        # Load data
        train_loader, test_loader = get_dataloaders(self.config, augment_train=use_aug)
        
        # Create model
        model = create_model(model_type, self.config)
        model = model.to(device)
        
        num_params = count_parameters(model)
        logger.info(f"Model: {model_type}, Parameters: {num_params:,}")
        
        # Create trainer
        trainer = Trainer(
            model=model,
            device=device,
            config=self.config,
            use_mixup=use_mixup,
            use_cutmix=use_cutmix,
            use_label_smoothing=use_ls,
            logger=logger
        )
        
        # Train
        start_time = time.time()
        
        history = trainer.train(
            train_loader=train_loader,
            val_loader=test_loader,
            num_epochs=self.config['training']['epochs'],
            checkpoint_path=str(ckpt_dir / 'best_model.pth')
        )
        
        train_time = time.time() - start_time
        logger.info(f"Training time: {train_time:.2f}s ({train_time/60:.2f} min)")
        
        # Evaluate
        evaluator = Evaluator(model=model, device=device, class_names=self.class_names)
        eval_results = evaluator.evaluate(test_loader)
        
        test_acc = eval_results['accuracy']
        logger.info(f"Test Accuracy: {test_acc:.2f}%")
        
        # Get failure cases
        fail_images, fail_labels, fail_preds, fail_probs = evaluator.get_failure_cases(test_loader, num_cases=16)
        
        # Save visualizations
        plot_training_curves(history, save_path=str(self.plots_dir / f"{exp_name}_training_curves.png"), show=False)
        plot_confusion_matrix(eval_results['confusion_matrix'], self.class_names, 
                            save_path=str(self.plots_dir / f"{exp_name}_confusion_matrix.png"), show=False)
        plot_per_class_accuracy(eval_results['per_class_accuracy'], self.class_names,
                              save_path=str(self.plots_dir / f"{exp_name}_per_class_accuracy.png"), show=False)
        
        if len(fail_images) > 0:
            plot_failure_cases(fail_images, fail_labels, fail_preds, fail_probs, self.class_names,
                            self.config['dataset']['mean'], self.config['dataset']['std'],
                            save_path=str(self.plots_dir / f"{exp_name}_misclassified.png"), show=False)
        
        # Save results
        result = {
            'model_name': exp_name,
            'accuracy': round(test_acc, 2),
            'training_time': round(train_time, 2),
            'parameters': num_params
        }
        
        # Save detailed results
        detailed_results = {
            'experiment': exp_name,
            'model_type': model_type,
            'test_accuracy': test_acc,
            'train_time': train_time,
            'num_parameters': num_params,
            'best_val_acc': trainer.best_val_acc,
            'history': history
        }
        
        with open(exp_dir / 'results.json', 'w') as f:
            json.dump(detailed_results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {exp_dir}")
        
        return result
    
    def run_all_experiments(self):
        """Run all four experiments."""
        print("\n" + "#"*70)
        print("# CV-ViT EXPERIMENT RUNNER")
        print("# Comparing CNN (ResNet18) and Vision Transformer on CIFAR-10")
        print("#"*70)
        
        experiments = [
            {
                'name': 'ResNet18_Baseline',
                'model_type': 'resnet18',
                'use_augmentation': False,
                'use_regularization': False,
                'use_mixup': False,
                'use_cutmix': False,
                'use_label_smoothing': False
            },
            {
                'name': 'ViT_Baseline',
                'model_type': 'vit',
                'use_augmentation': False,
                'use_regularization': False,
                'use_mixup': False,
                'use_cutmix': False,
                'use_label_smoothing': False
            },
            {
                'name': 'ViT_Augmentation',
                'model_type': 'vit',
                'use_augmentation': True,
                'use_regularization': False,
                'use_mixup': True,
                'use_cutmix': False,
                'use_label_smoothing': False
            },
            {
                'name': 'ViT_Augmentation_Regularization',
                'model_type': 'vit',
                'use_augmentation': True,
                'use_regularization': True,
                'use_mixup': True,
                'use_cutmix': False,
                'use_label_smoothing': True
            }
        ]
        
        for exp_config in experiments:
            result = self.run_single_experiment(exp_config)
            self.results.append(result)
        
        # Save CSV
        df = pd.DataFrame(self.results)
        csv_path = self.results_dir / 'experiment_results.csv'
        df.to_csv(csv_path, index=False)
        
        # Print summary
        print("\n" + "="*70)
        print("EXPERIMENT SUMMARY")
        print("="*70)
        print(df.to_string(index=False))
        print(f"\nResults saved to: {csv_path}")
        print(f"Plots saved to: {self.plots_dir}")
        print(f"Checkpoints saved to: {self.checkpoints_dir}")
        
        return df


def main():
    """Main entry point."""
    runner = ExperimentRunner()
    runner.run_all_experiments()


if __name__ == '__main__':
    main()
