# data_cleaning.py
import pandas as pd
import numpy as np

def load_and_clean(filepath='heart.csv'):
    df = pd.read_csv(filepath)

    print("=" * 50)
    print("ORIGINAL SHAPE:", df.shape)
    print("Missing Values:\n", df.isnull().sum())
    print("Duplicates:", df.duplicated().sum())

    #  1. Drop duplicates 
    df.drop_duplicates(inplace=True)


    for col in df.columns:
        if col == 'target':
            continue
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    # 3. Fix types 
    for col in ['sex', 'fbs', 'exang', 'target']:
        if col in df.columns:
            df[col] = df[col].astype(int)

    #  4. Remove outliers (IQR method) 
    outlier_cols = ['trestbps', 'chol', 'thalach', 'oldpeak']
    before = len(df)
    for col in outlier_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df = df[(df[col] >= Q1 - 1.5 * IQR) &
                    (df[col] <= Q3 + 1.5 * IQR)]

    print(f"Outliers removed: {before - len(df)} rows")
    df.reset_index(drop=True, inplace=True)
    print("CLEANED SHAPE:", df.shape)
    print("=" * 50)
    return df


def train_test_split_np(X, y, test_size=0.2, seed=42):
    """Manual train/test split using numpy"""
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    split   = int(len(X) * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X_train, X_test):
    """Manual StandardScaler using numpy"""
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8   
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def get_feature_target(df):
    X = df.drop('target', axis=1).values.astype(np.float32)
    y = df['target'].values.astype(np.float32)
    return X, y