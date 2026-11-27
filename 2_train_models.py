import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout

print("Loading preprocessed 100,000 dataset...")
X_train = np.load('dataset/X_train.npy')
X_test = np.load('dataset/X_test.npy')
y_train = np.load('dataset/y_train.npy')
y_test = np.load('dataset/y_test.npy')

print("\nTraining Random Forest (150 Trees)...")
start = time.time()
rf_model = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
print(f"Random Forest trained in {time.time() - start:.2f} seconds.")
joblib.dump(rf_model, 'dataset/rf_model.pkl')

print("\nTraining XGBoost...")
start = time.time()
xgb_model = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train)
print(f"XGBoost trained in {time.time() - start:.2f} seconds.")
joblib.dump(xgb_model, 'dataset/xgb_model.pkl')

print("\nTraining Hybrid CNN-LSTM...")
X_train_3d = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

cnn_lstm = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

cnn_lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

start = time.time()
cnn_lstm.fit(X_train_3d, y_train, epochs=8, batch_size=256, validation_split=0.1, verbose=1)
print(f"Hybrid CNN-LSTM trained in {time.time() - start:.2f} seconds.")
cnn_lstm.save('dataset/cnn_lstm_model.keras')

print("\nAll models trained on 100,000 records and saved successfully!")