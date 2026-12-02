# utils.py
# Utility functions for Heart Disease Prediction Project
# Uses only: numpy, pandas, torch

import numpy as np
import pandas as pd
import torch
import os
import json
from datetime import datetime


# 1. DATA UTILITIES

def train_test_split_np(X, y, test_size=0.2, seed=42):
    """
    Split arrays into train and test sets.
    Returns: X_train, X_test, y_train, y_test
    """
    np.random.seed(seed)
    indices   = np.random.permutation(len(X))
    split     = int(len(X) * (1 - test_size))
    train_idx = indices[:split]
    test_idx  = indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X_train, X_test):
    """
    Standardize features using training set mean and std.
    Returns: X_train_scaled, X_test_scaled, mean, std
    """
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def scale_single(x, mean, std):
    """Scale a single input sample using saved mean and std."""
    return (x - mean) / (std + 1e-8)


def get_feature_target(df):
    """Split dataframe into numpy X and y arrays."""
    X = df.drop('target', axis=1).values.astype(np.float32)
    y = df['target'].values.astype(np.float32)
    return X, y


def check_class_balance(y):
    """Print class distribution of target variable."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    print("\n── Class Balance ──────────────────────")
    for cls, cnt in zip(unique, counts):
        label = "No Disease" if cls == 0 else "Disease"
        bar   = "" * int(cnt / total * 40)
        print(f"  {label:12s} ({int(cls)}): {cnt:4d}  {bar}  {cnt/total:.1%}")
    print("──────────────────────────────────────\n")



def accuracy(y_true, y_pred_prob, threshold=0.5):
    """Binary classification accuracy."""
    y_pred = (y_pred_prob >= threshold).astype(int)
    return float(np.mean(y_pred == y_true.astype(int)))


def confusion_matrix_np(y_true, y_pred_prob, threshold=0.5):
    """
    Returns 2x2 confusion matrix:
    [[TN, FP],
     [FN, TP]]                 
    """
    y_pred = (y_pred_prob >= threshold).astype(int)
    y_true = y_true.astype(int)
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    return np.array([[TN, FP], [FN, TP]]), TP, TN, FP, FN


def precision_recall_f1(y_true, y_pred_prob, threshold=0.5):
    """Returns precision, recall, and F1 score."""
    _, TP, TN, FP, FN = confusion_matrix_np(y_true, y_pred_prob, threshold)
    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    return float(precision), float(recall), float(f1)


def specificity(y_true, y_pred_prob, threshold=0.5):
    """True Negative Rate."""
    _, TP, TN, FP, FN = confusion_matrix_np(y_true, y_pred_prob, threshold)
    return float(TN / (TN + FP + 1e-8))


def roc_auc_np(y_true, y_scores, n_thresholds=100):
    """
    Compute AUC-ROC using trapezoidal rule.
    Returns: auc (float), fpr array, tpr array
    """
    thresholds = np.linspace(0, 1, n_thresholds)
    tprs, fprs = [], []
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        tprs.append(TP / (TP + FN + 1e-8))
        fprs.append(FP / (FP + TN + 1e-8))

    fprs = np.array(fprs)
    tprs = np.array(tprs)
    idx  = np.argsort(fprs)
    auc  = float(abs(np.trapezoid(tprs[idx], fprs[idx])))
    return auc, fprs[idx], tprs[idx]


def best_threshold(y_true, y_scores, n_thresholds=100):
    """
    Find the best threshold by maximizing F1 score.
    Returns: best_threshold (float), best_f1 (float)
    """
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        _, _, f1 = precision_recall_f1(y_true, y_scores, threshold=t)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t
    return float(best_t), float(best_f1)


def print_metrics(y_true, y_pred_prob, threshold=0.5, title="Evaluation"):
    """Print a full metrics report to console."""
    acc            = accuracy(y_true, y_pred_prob, threshold)
    prec, rec, f1  = precision_recall_f1(y_true, y_pred_prob, threshold)
    spec           = specificity(y_true, y_pred_prob, threshold)
    auc, _, _      = roc_auc_np(y_true, y_pred_prob)
    cm, TP, TN, FP, FN = confusion_matrix_np(y_true, y_pred_prob, threshold)

    print(f"\n{'='*45}")
    print(f"  {title}")
    print(f"{'='*45}")
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision   : {prec:.4f}")
    print(f"  Recall      : {rec:.4f}")
    print(f"  Specificity : {spec:.4f}")
    print(f"  F1 Score    : {f1:.4f}")
    print(f"  AUC-ROC     : {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"              Predicted")
    print(f"           No Disease  Disease")
    print(f"  Actual No Disease [{TN:4d}]    [{FP:4d}]")
    print(f"  Actual Disease    [{FN:4d}]    [{TP:4d}]")
    print(f"{'='*45}\n")

    return {
        'accuracy': acc, 'precision': prec,
        'recall': rec, 'specificity': spec,
        'f1': f1, 'auc': auc,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN
    }


# 3. MODEL SAVE / LOAD UTILITIE

def save_model(model, mean, std, path='saved_model'):
    """Save PyTorch model weights + scaler to disk."""
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(path, 'model.pth'))
    np.save(os.path.join(path, 'scaler_mean.npy'), mean)
    np.save(os.path.join(path, 'scaler_std.npy'),  std)
    print(f" Model saved to '{path}/'")


def load_model_weights(model, path='saved_model'):
    """Load saved weights into a PyTorch model."""
    weights_path = os.path.join(path, 'model.pth')
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"model.pth not found in '{path}/'. Run main.py first!"
        )
    model.load_state_dict(
        torch.load(weights_path, map_location='cpu')
    )
    model.eval()
    return model


def load_scaler(path='saved_model'):
    """Load saved mean and std numpy arrays."""
    mean_path = os.path.join(path, 'scaler_mean.npy')
    std_path  = os.path.join(path, 'scaler_std.npy')
    if not os.path.exists(mean_path):
        raise FileNotFoundError(
            f"scaler_mean.npy not found in '{path}/'. Run main.py first!"
        )
    mean = np.load(mean_path)
    std  = np.load(std_path)
    return mean, std


def check_saved_files(path='saved_model'):
    """Check which model files exist and print status."""
    files = ['model.pth', 'scaler_mean.npy', 'scaler_std.npy']
    print("\n── Saved Files Status ─────────────────")
    all_ok = True
    for f in files:
        full = os.path.join(path, f)
        exists = os.path.exists(full)
        status = " Found" if exists else " Missing"
        print(f"  {status}  {full}")
        if not exists:
            all_ok = False
    if not all_ok:
        print("\n  ⚠️  Run main.py to generate missing files.")
    print("───────────────────────────────────────\n")
    return all_ok


# 4. PREDICTION UTILITIES

def predict_single(model, mean, std, input_array, threshold=0.5):
    """
    Predict for one patient.
    input_array: numpy array of shape (13,) or (1, 13)

    Returns:
        prediction (int): 0 or 1
        probability (float): disease probability
        risk_level (str): Low / Medium / High
    """
    x = np.array(input_array, dtype=np.float32).reshape(1, -1)
    x_scaled = (x - mean) / (std + 1e-8)
    tensor   = torch.tensor(x_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        prob = model(tensor).item()

    prediction = 1 if prob >= threshold else 0
    risk_level = (
        "Low"    if prob < 0.4 else
        "Medium" if prob < 0.7 else
        "High"
    )
    return prediction, float(prob), risk_level


def predict_batch(model, mean, std, X, threshold=0.5):
    """
    Predict for a batch of patients.
    X: numpy array of shape (N, 13)

    Returns:
        predictions (np.array): shape (N,)
        probabilities (np.array): shape (N,)
    """
    X_scaled = (X.astype(np.float32) - mean) / (std + 1e-8)
    tensor   = torch.tensor(X_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        probs = model(tensor).numpy()

    predictions = (probs >= threshold).astype(int)
    return predictions, probs


# 5. TRAINING UTILITIES


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_device():
    """Return available device (GPU if available, else CPU)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device


def count_parameters(model):
    """Count total trainable parameters in a PyTorch model."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total:,}")
    return total


def save_training_log(history, metrics_dict, path='training_log.json'):
    """Save training history and final metrics to a JSON file."""
    log = {
        'timestamp'   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'final_metrics': metrics_dict,
        'history'     : {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_loss'  : [float(x) for x in history['val_loss']],
            'train_acc' : [float(x) for x in history['train_acc']],
            'val_acc'   : [float(x) for x in history['val_acc']],
        }
    }
    with open(path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f" Training log saved to '{path}'")


# 6. FEATURE INFO

FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal'
]

FEATURE_DESCRIPTIONS = {
    'age'     : 'Age in years',
    'sex'     : 'Sex (1=Male, 0=Female)',
    'cp'      : 'Chest pain type (0-3)',
    'trestbps': 'Resting blood pressure (mm Hg)',
    'chol'    : 'Serum cholesterol (mg/dl)',
    'fbs'     : 'Fasting blood sugar > 120 mg/dl (1=Yes, 0=No)',
    'restecg' : 'Resting ECG results (0-2)',
    'thalach' : 'Maximum heart rate achieved',
    'exang'   : 'Exercise induced angina (1=Yes, 0=No)',
    'oldpeak' : 'ST depression induced by exercise',
    'slope'   : 'Slope of peak exercise ST segment (0-2)',
    'ca'      : 'Number of major vessels (0-3)',
    'thal'    : 'Thalassemia (1=Normal, 2=Fixed, 3=Reversible)'
}

NORMAL_RANGES = {
    'age'     : (20,  80),
    'trestbps': (90,  120),
    'chol'    : (125, 200),
    'thalach' : (100, 200),
    'oldpeak' : (0.0, 2.0),
}

def flag_abnormal(input_dict):
    """
    Check if any patient values are outside normal ranges.
    input_dict: {'age': 63, 'trestbps': 145, ...}
    Returns list of warning strings.
    """
    warnings = []
    for feat, (low, high) in NORMAL_RANGES.items():
        val = input_dict.get(feat)
        if val is not None:
            if val < low:
                warnings.append(f"  {feat} = {val} is below normal ({low}–{high})")
            elif val > high:
                warnings.append(f"  {feat} = {val} is above normal ({low}–{high})")
    return warnings



# 7. QUICK SELF-TEST

if __name__ == '__main__':
    print("Running utils.py self-test...\n")

    # Test metrics
    y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    y_prob = np.array([0.1, 0.8, 0.7, 0.3, 0.9, 0.4, 0.2, 0.6])

    metrics = print_metrics(y_true, y_prob, title="Self-Test Metrics")

    auc, fpr, tpr = roc_auc_np(y_true, y_prob)
    print(f"AUC: {auc:.4f}")

    bt, bf1 = best_threshold(y_true, y_prob)
    print(f"Best threshold: {bt:.2f}  (F1={bf1:.4f})")

    # Test abnormal flags
    patient = {'age': 72, 'trestbps': 160, 'chol': 350, 'thalach': 95}
    flags = flag_abnormal(patient)
    print("\nAbnormal value flags:")
    for w in flags:
        print(" ", w)

    # Test seed + device
    set_seed(42)
    get_device()

    print("\n  utils.py self-test passed!")