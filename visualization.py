# visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from model import confusion_matrix_np, roc_auc_np

sns.set_theme(style="whitegrid")

def plot_target_distribution(df):
    counts = df['target'].value_counts()
    plt.figure(figsize=(6, 5))
    bars = plt.bar(['No Disease', 'Disease'], counts.values,
                   color=["#922ecc", "#64e73c"], edgecolor='black')
    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1, str(val), ha='center', fontsize=12)
    plt.title('Heart Disease Distribution', fontsize=14)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df):
    plt.figure(figsize=(13, 9))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
                mask=mask, linewidths=0.5)
    plt.title('Feature Correlation Heatmap', fontsize=14)
    plt.tight_layout()
    plt.show()

def plot_feature_distributions(df):
    cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        for t, color, label in [(0,'#2ecc71','No Disease'),(1,'#e74c3c','Disease')]:
            subset = df[df['target']==t][col]
            axes[i].hist(subset, bins=20, alpha=0.6,
                         color=color, label=label, edgecolor='white')
        axes[i].set_title(col)
        axes[i].legend()
    axes[-1].set_visible(False)
    plt.suptitle('Feature Distributions by Target', fontsize=15)
    plt.tight_layout()
    plt.show()

def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss', color='#3498db')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='#e74c3c')
    ax1.set_title('Loss Curve'), ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history['train_acc'], label='Train Acc', color='#2ecc71')
    ax2.plot(history['val_acc'],   label='Val Acc',   color='#f39c12')
    ax2.set_title('Accuracy Curve'), ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.suptitle('Training History', fontsize=14)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred_prob):
    cm = confusion_matrix_np(y_true, y_pred_prob)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease','Disease'],
                yticklabels=['No Disease','Disease'],
                linewidths=1)
    plt.title('Confusion Matrix'), plt.xlabel('Predicted'), plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()

def plot_roc_curve(y_true, y_scores):
    auc, fprs, tprs = roc_auc_np(y_true, y_scores)
    plt.figure(figsize=(7, 6))
    plt.plot(fprs, tprs, color='#e74c3c', lw=2, label=f'AUC = {auc:.3f}')
    plt.plot([0,1],[0,1], 'k--')
    plt.xlabel('False Positive Rate'), plt.ylabel('True Positive Rate')
    plt.title('ROC Curve'), plt.legend()
    plt.tight_layout()
    plt.show()