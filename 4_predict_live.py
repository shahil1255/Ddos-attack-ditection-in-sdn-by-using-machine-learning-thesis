import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

print("Loading pre-trained models...")
rf_model = joblib.load('dataset/rf_model.pkl')
xgb_model = joblib.load('dataset/xgb_model.pkl')
cnn_lstm = load_model('dataset/cnn_lstm_model.keras')

df = pd.read_csv('dataset/sdn_dataset.csv')
df = df.replace([np.inf, -np.inf], np.nan).dropna()

top_20_features = [
    'Init Bwd Win Byts', 'Idle Mean', 'Bwd Pkt Len Std', 'Active Mean',
    'Bwd Pkt Len Max', 'TotLen Bwd Pkts', 'Flow IAT Std', 'Bwd Pkt Len Mean',
    'Fwd IAT Std', 'Flow IAT Max', 'Fwd IAT Max', 'Fwd IAT Mean',
    'Flow Duration', 'ACK Flag Cnt', 'Fwd IAT Tot', 'Flow IAT Min',
    'Pkt Size Avg', 'Protocol', 'Tot Fwd Pkts', 'Tot Bwd Pkts'
]

scaler = StandardScaler()
scaler.fit(df[top_20_features])

sample_flows = df.sample(n=10, random_state=99)
X_sample = scaler.transform(sample_flows[top_20_features])
X_sample_3d = X_sample.reshape((X_sample.shape[0], X_sample.shape[1], 1))
actual_labels = sample_flows['Label'].values

rf_preds = rf_model.predict(X_sample)
xgb_preds = xgb_model.predict(X_sample)
dl_probs = cnn_lstm.predict(X_sample_3d, verbose=0).flatten()
dl_preds = (dl_probs > 0.5).astype(int)

label_map = {0: 'DDoS', 1: 'Normal'}

print("\n--- LIVE TRAFFIC DETECTION RESULTS ---")
print(f"{'Flow #':<8} {'Actual':<10} {'Random Forest':<16} {'XGBoost':<12} {'CNN-LSTM':<12}")
print("-" * 62)

for i in range(len(sample_flows)):
    print(f"{i+1:<8} {actual_labels[i]:<10} {label_map[rf_preds[i]]:<16} {label_map[xgb_preds[i]]:<12} {label_map[dl_preds[i]]:<12}")