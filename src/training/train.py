import hashlib
import json
import os
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def calculate_data_hash(df: pd.DataFrame) -> str:
    """Calculate a simple hash of the training data."""
    # Convert to string and hash
    data_str = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.sha256(data_str.tobytes()).hexdigest()

def train_model(data_path: str, artifacts_dir: str, seed: int = 42):
    """Train the model and save versioned artifacts."""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Feature setup
    num_features = ['age', 'duration', 'credit_amount']
    cat_features = ['checking_status', 'credit_history', 'purpose', 'savings_status', 'employment']
    target = 'target'
    
    X = df[num_features + cat_features]
    y = df[target]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    
    # Pipeline
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ])
    
    # Fit preprocessor
    print("Fitting preprocessor...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save preprocessor
    os.makedirs(artifacts_dir, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(artifacts_dir, 'preprocessor.joblib'))
    
    # Train LightGBM
    print("Training LightGBM model...")
    model = lgb.LGBMClassifier(
        random_state=seed,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8
    )
    model.fit(
        X_train_processed, y_train,
        eval_set=[(X_test_processed, y_test)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)]
    )
    
    # Save model
    model_path = os.path.join(artifacts_dir, 'model.txt')
    model.booster_.save_model(model_path)
    
    # Evaluate
    y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    brier = brier_score_loss(y_test, y_pred_proba)
    
    print(f"Test AUC: {auc:.4f}")
    print(f"Test Brier Score: {brier:.4f}")
    
    # Save Feature Schema (useful for API validation/drift)
    schema = {
        'num_features': num_features,
        'cat_features': cat_features,
        'target': target
    }
    with open(os.path.join(artifacts_dir, 'schema.json'), 'w') as f:
        json.dump(schema, f, indent=2)
        
    # Save Metadata
    metadata = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'model_version': '1.0.0',
        'metrics': {
            'auc': auc,
            'brier_score': brier
        },
        'data_hash': calculate_data_hash(df),
        'training_seed': seed
    }
    with open(os.path.join(artifacts_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
        
    # Save reference data distributions for PSI monitoring
    # We will save the means/value counts of the training data
    ref_data = {}
    for col in num_features:
        # Quantile bins for numerical features
        bins = np.percentile(X_train[col], [0, 25, 50, 75, 100])
        # Slight adjustment to make edges inclusive
        bins[0] -= 0.001
        bins[-1] += 0.001
        counts, _ = np.histogram(X_train[col], bins=bins)
        ref_data[col] = {
            'type': 'num',
            'bins': bins.tolist(),
            'counts': counts.tolist(),
            'total': len(X_train)
        }
    for col in cat_features:
        counts = X_train[col].value_counts().to_dict()
        ref_data[col] = {
            'type': 'cat',
            'counts': counts,
            'total': len(X_train)
        }
        
    with open(os.path.join(artifacts_dir, 'reference_stats.json'), 'w') as f:
        json.dump(ref_data, f, indent=2)
        
    print(f"Artifacts saved to {artifacts_dir}/")

if __name__ == "__main__":
    train_model(data_path="data/train.csv", artifacts_dir="artifacts/")
