# main.py 
import torch
import numpy as np
from torch.utils.data import DataLoader

from data_cleaning import load_and_clean, get_feature_target, train_test_split_np, standardize
from model import HeartDataset, HeartModel, train_model, accuracy, precision_recall_f1, roc_auc_np

# Load & clean 
df = load_and_clean('heart.csv')
X, y = get_feature_target(df)

# Split & scale 
X_train, X_test, y_train, y_test = train_test_split_np(X, y, test_size=0.2)
X_train, X_test, mean, std = standardize(X_train, X_test)

# DataLoaders 
train_loader = DataLoader(HeartDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader   = DataLoader(HeartDataset(X_test,  y_test),  batch_size=64)

# Train 
model = HeartModel(input_dim=X_train.shape[1])
model, history = train_model(model, train_loader, val_loader,
                              epochs=50, lr=0.001, patience=10)

#  Evaluate 
model.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_probs  = model(X_test_t).numpy()

acc           = accuracy(y_test, y_probs)
prec, rec, f1 = precision_recall_f1(y_test, y_probs)
auc, _, _     = roc_auc_np(y_test, y_probs)

print("\n" + "="*45)
print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print(f"  AUC-ROC   : {auc:.4f}")
print("="*45)

# SAVE 
torch.save(model.state_dict(), 'heart_model.pth')
np.save('scaler_mean.npy', mean)
np.save('scaler_std.npy',  std)

print("\n Files saved successfully!")
print("   heart_model.pth")
print("   scaler_mean.npy")
print("   scaler_std.npy")
print("\nNow run: streamlit run app.py")