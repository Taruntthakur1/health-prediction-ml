# model.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

#  Dataset 
class HeartDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


#  Model 
class HeartModel(nn.Module):
    def __init__(self, input_dim):
        super(HeartModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x).squeeze()


# Metrics 
def accuracy(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(int)
    return np.mean(y_pred == y_true)

def confusion_matrix_np(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(int)
    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    return np.array([[TN, FP], [FN, TP]])

def precision_recall_f1(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(int)
    TP = np.sum((y_pred == 1) & (y_true == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1

def roc_auc_np(y_true, y_scores):
    """Manual AUC-ROC using numpy"""
    thresholds = np.linspace(0, 1, 100)
    tprs, fprs = [], []
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        TN = np.sum((y_pred == 0) & (y_true == 0))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        tprs.append(TP / (TP + FN + 1e-8))
        fprs.append(FP / (FP + TN + 1e-8))
    # AUC via trapezoidal rule
    fprs, tprs = np.array(fprs), np.array(tprs)
    sorted_idx = np.argsort(fprs)
    auc = np.trapezoid(tprs[sorted_idx], fprs[sorted_idx])
    return abs(auc), fprs[sorted_idx], tprs[sorted_idx]


#  Training loop 
def train_model(model, train_loader, val_loader,
                epochs=100, lr=0.001, patience=15):

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

    history = {'train_loss': [], 'val_loss': [],
               'train_acc':  [], 'val_acc':  []}

    best_val_loss = float('inf')
    patience_counter = 0
    best_weights = None

    for epoch in range(epochs):
        # ── Train ──
        model.train()
        train_losses, train_preds, train_labels = [], [], []
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output = model(X_batch)
            loss   = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            train_preds.extend(output.detach().numpy())
            train_labels.extend(y_batch.numpy())

        #  Validate 
        model.eval()
        val_losses, val_preds, val_labels = [], [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                output = model(X_batch)
                loss   = criterion(output, y_batch)
                val_losses.append(loss.item())
                val_preds.extend(output.numpy())
                val_labels.extend(y_batch.numpy())

        t_loss = np.mean(train_losses)
        v_loss = np.mean(val_losses)
        t_acc  = accuracy(np.array(train_labels), np.array(train_preds))
        v_acc  = accuracy(np.array(val_labels),   np.array(val_preds))

        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)

        scheduler.step(v_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d} | "
                  f"Train Loss: {t_loss:.4f} Acc: {t_acc:.3f} | "
                  f"Val Loss: {v_loss:.4f} Acc: {v_acc:.3f}")

        # Early stopping
        if v_loss < best_val_loss:
            best_val_loss    = v_loss
            best_weights     = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏹ Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_weights)
    return model, history