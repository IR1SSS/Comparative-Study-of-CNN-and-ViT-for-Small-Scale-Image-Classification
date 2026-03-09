"""Experiments module containing all four experiment configurations."""

import torch
import time
import pandas as pd

from models import create_model
from data import get_dataloaders
from training import Trainer
from evaluation import Evaluator
from utils import (
    set_seed, get_device, create_experiment_dir, setup_logger,
    count_parameters, log_experiment_results, get_cifar10_labels
)
from visualization import (
    plot_training_curves, plot_confusion_matrix, plot_failure_cases,
    plot_per_class_accuracy, plot_experiment_comparison, save_results_to_json
)


def run_experiment(config, experiment_name, model_type, use_augmentation=False,
                  use_regularization=False, use_mixup=False, use_cutmix=False, use_label_smoothing=False):
    print("\n" + "="*60)
    print(f"Running Experiment: {experiment_name}")
    print("="*60)
    
    set_seed(config['experiment']['seed'])
    
    device = get_device(config)
    
    exp_dir, ckpt_dir = create_experiment_dir(config, experiment_name)
    
    logger = setup_logger(experiment_name, config['experiment']['log_dir'], experiment_name)
    
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Model: {model_type}")
    logger.info(f"Augmentation: {use_augmentation}")
    logger.info(f"Regularization: {use_regularization}")
    logger.info(f"MixUp: {use_mixup}")
    logger.info(f"CutMix: {use_cutmix}")
    logger.info(f"Label Smoothing: {use_label_smoothing}")
    
    logger.info("Loading CIFAR-10 dataset...")
    train_loader, test_loader = get_dataloaders(config, augment_train=use_augmentation)
    logger.info(f"Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
    
    logger.info(f"Creating {model_type} model...")
    model = create_model(model_type, config)
    model = model.to(device)
    
    num_params = count_parameters(model)
    logger.info(f"Model parameters: {num_params:,}")
    
    trainer = Trainer(
        model=model,
        device=device,
        config=config,
        use_mixup=use_mixup,
        use_cutmix=use_cutmix,
        use_label_smoothing=use_label_smoothing,
        logger=logger
    )
    
    logger.info("Starting training...")
    start_time = time.time()
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=config['training']['epochs'],
        checkpoint_path=str(ckpt_dir / "best_model.pth")
    )
    
    train_time = time.time() - start_time
    logger.info(f"Training completed in {train_time:.2f}s ({train_time/60:.2f} minutes)")
    
    logger.info("Evaluating model...")
    evaluator = Evaluator(model=model, device=device, class_names=get_cifar10_labels())
    
    eval_results = evaluator.evaluate(test_loader)
    logger.info(f"Test Accuracy: {eval_results['accuracy']:.2f}%")
    
    failure_images, failure_labels, failure_preds, failure_probs = evaluator.get_failure_cases(test_loader, num_cases=16)
    
    logger.info("Generating visualizations...")
    
    plot_training_curves(history, save_path=str(exp_dir / "training_curves.png"), show=False)
    plot_confusion_matrix(eval_results['confusion_matrix'], get_cifar10_labels(), save_path=str(exp_dir / "confusion_matrix.png"), show=False, normalize=True)
    plot_per_class_accuracy(eval_results['per_class_accuracy'], get_cifar10_labels(), save_path=str(exp_dir / "per_class_accuracy.png"), show=False)
    
    if len(failure_images) > 0:
        plot_failure_cases(failure_images, failure_labels, failure_preds, failure_probs, get_cifar10_labels(),
                         config['dataset']['mean'], config['dataset']['std'], save_path=str(exp_dir / "failure_cases.png"), show=False)
    
    results = {
        'experiment_name': experiment_name,
        'model_type': model_type,
        'use_augmentation': use_augmentation,
        'use_regularization': use_regularization,
        'num_params': num_params,
        'train_time': train_time,
        'best_val_acc': trainer.best_val_acc,
        'test_accuracy': eval_results['accuracy'],
        'val_accuracy': max(history['val_acc']),
        'per_class_accuracy': eval_results['per_class_accuracy'].tolist(),
        'train_loss_history': history['train_loss'],
        'val_loss_history': history['val_loss'],
        'train_acc_history': history['train_acc'],
        'val_acc_history': history['val_acc'],
        'epoch_times': history['epoch_times']
    }
    
    save_results_to_json(results, str(exp_dir / "results.json"))
    logger.info(f"Results saved to {exp_dir}")
    
    return results


def run_exp1_resnet_baseline(config):
    return run_experiment(config=config, experiment_name="Exp1_ResNet18_Baseline", model_type="resnet18")


def run_exp2_vit_baseline(config):
    return run_experiment(config=config, experiment_name="Exp2_ViT_Baseline", model_type="vit")


def run_exp3_vit_augmentation(config):
    return run_experiment(config=config, experiment_name="Exp3_ViT_Augmentation", model_type="vit",
                         use_augmentation=True, use_mixup=config['augmentation']['use_mixup'],
                         use_cutmix=not config['augmentation']['use_mixup'])


def run_exp4_vit_augmentation_regularization(config):
    return run_experiment(config=config, experiment_name="Exp4_ViT_Augmentation_Regularization", model_type="vit",
                         use_augmentation=True, use_regularization=True, use_mixup=config['augmentation']['use_mixup'],
                         use_cutmix=not config['augmentation']['use_mixup'], use_label_smoothing=True)


def run_all_experiments(config):
    print("\n" + "="*80)
    print("RUNNING ALL EXPERIMENTS")
    print("="*80)
    
    results = {}
    
    results['exp1_resnet18'] = run_exp1_resnet_baseline(config)
    results['exp2_vit_baseline'] = run_exp2_vit_baseline(config)
    results['exp3_vit_augmentation'] = run_exp3_vit_augmentation(config)
    results['exp4_vit_aug_reg'] = run_exp4_vit_augmentation_regularization(config)
    
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    
    summary_data = []
    for exp_name, exp_results in results.items():
        print(f"\n{exp_name}:")
        print(f"  Test Accuracy: {exp_results['test_accuracy']:.2f}%")
        print(f"  Parameters: {exp_results['num_params']:,}")
        print(f"  Training Time: {exp_results['train_time']/60:.2f} minutes")
        
        summary_data.append({
            'experiment': exp_name,
            'test_accuracy': exp_results['test_accuracy'],
            'num_params': exp_results['num_params'],
            'train_time': exp_results['train_time']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = "experiments/results/summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")
    
    return results
