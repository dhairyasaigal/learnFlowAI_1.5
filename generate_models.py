#!/usr/bin/env python
"""
Generate properly trained LSTM models for LearnFlow.
Uses the synthetic data generator for realistic training data.

Models:
  1. Forgetting Curve LSTM — predicts recall probability (binary)
     Input: (batch, 10, 5)  Output: sigmoid 0-1
  2. Backlog Severity LSTM — predicts backlog severity (regression)
     Input: (batch, 14, 6)  Output: sigmoid 0-1 (scaled to 0-10)
"""

import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path

# ── Setup paths ────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Add project root to path so we can import ml module
sys.path.insert(0, str(BASE_DIR))

from ml.data_generator import (
    generate_forgetting_sequences,
    generate_backlog_sequences,
)

print("=" * 60)
print("🧠 LearnFlow — LSTM Model Training Pipeline")
print("=" * 60)


# ── 1. Generate synthetic training data ────────────────────────
print("\n📊 [1/6] Generating synthetic forgetting curve data...")
X_f, y_f = generate_forgetting_sequences(n_sequences=50000, seq_len=10, save=False)

print("\n📊 [2/6] Generating synthetic backlog severity data...")
X_b, y_b = generate_backlog_sequences(n_sequences=40000, seq_len=14, save=False)


# ── 2. Train/val/test split ───────────────────────────────────
def split_data(X, y, val_ratio=0.15, test_ratio=0.05):
    n = len(X)
    indices = np.random.permutation(n)
    X, y = X[indices], y[indices]

    n_test  = int(n * test_ratio)
    n_val   = int(n * val_ratio)
    n_train = n - n_val - n_test

    return {
        "X_train": X[:n_train],
        "y_train": y[:n_train],
        "X_val":   X[n_train:n_train + n_val],
        "y_val":   y[n_train:n_train + n_val],
        "X_test":  X[n_train + n_val:],
        "y_test":  y[n_train + n_val:],
    }


np.random.seed(42)
tf.random.set_seed(42)

print("\n✂️  [3/6] Splitting data into train/val/test...")
f_splits = split_data(X_f, y_f)
b_splits = split_data(X_b, y_b)

print(f"  Forgetting — Train: {f_splits['X_train'].shape}  Val: {f_splits['X_val'].shape}  Test: {f_splits['X_test'].shape}")
print(f"  Backlog    — Train: {b_splits['X_train'].shape}  Val: {b_splits['X_val'].shape}  Test: {b_splits['X_test'].shape}")


# ── 3. Build & train Forgetting Curve LSTM ─────────────────────
print("\n🔨 [4/6] Training Forgetting Curve LSTM...")
print("  Architecture: LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16) → Dense(1, sigmoid)")
print(f"  Input shape: (batch, 10, 5)  |  Task: Binary classification (recall vs forget)")

forgetting_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, activation='tanh', input_shape=(10, 5), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, activation='tanh'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

forgetting_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', 'mae']
)

f_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6
    )
]

f_history = forgetting_model.fit(
    f_splits['X_train'], f_splits['y_train'],
    validation_data=(f_splits['X_val'], f_splits['y_val']),
    epochs=50,
    batch_size=64,
    callbacks=f_callbacks,
    verbose=1
)

# Evaluate on test set
f_test_results = forgetting_model.evaluate(
    f_splits['X_test'], f_splits['y_test'], verbose=0
)
print(f"\n  ✅ Forgetting Model — Test Loss: {f_test_results[0]:.4f}  "
      f"Test Accuracy: {f_test_results[1]:.4f}  Test MAE: {f_test_results[2]:.4f}")

forgetting_path = MODELS_DIR / "forgetting_model.h5"
forgetting_model.save(str(forgetting_path))
print(f"  💾 Saved to: {forgetting_path}")


# ── 4. Build & train Backlog Severity LSTM ─────────────────────
print("\n🔨 [5/6] Training Backlog Severity LSTM...")
print("  Architecture: LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16) → Dense(1, sigmoid)")
print(f"  Input shape: (batch, 14, 6)  |  Task: Regression (severity 0-1)")

backlog_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, activation='tanh', input_shape=(14, 6), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, activation='tanh'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

backlog_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

b_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6
    )
]

b_history = backlog_model.fit(
    b_splits['X_train'], b_splits['y_train'],
    validation_data=(b_splits['X_val'], b_splits['y_val']),
    epochs=50,
    batch_size=64,
    callbacks=b_callbacks,
    verbose=1
)

# Evaluate on test set
b_test_results = backlog_model.evaluate(
    b_splits['X_test'], b_splits['y_test'], verbose=0
)
print(f"\n  ✅ Backlog Model — Test Loss (MSE): {b_test_results[0]:.4f}  "
      f"Test MAE: {b_test_results[1]:.4f}")

backlog_path = MODELS_DIR / "backlog_model.h5"
backlog_model.save(str(backlog_path))
print(f"  💾 Saved to: {backlog_path}")


# ── 5. Verification — quick inference test ─────────────────────
print("\n🧪 [6/6] Running inference verification...")

# Test forgetting model
test_input_f = np.random.rand(1, 10, 5).astype(np.float32)
pred_f = forgetting_model.predict(test_input_f, verbose=0)
print(f"  Forgetting model — sample prediction: {pred_f[0][0]:.4f} (expected: 0-1 recall probability)")

# Test backlog model
test_input_b = np.random.rand(1, 14, 6).astype(np.float32)
pred_b = backlog_model.predict(test_input_b, verbose=0)
print(f"  Backlog model    — sample prediction: {pred_b[0][0]:.4f} (expected: 0-1 severity)")

print("\n" + "=" * 60)
print("✅ Both LSTM models trained and saved successfully!")
print("=" * 60)
print(f"\nModels location: {MODELS_DIR}")
print(f"  • forgetting_model.h5 — Recall probability predictor")
print(f"  • backlog_model.h5    — Backlog severity predictor")
print("\nYou can now run: python app.py")
