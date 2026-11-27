import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

X_test = np.load('dataset/X_test.npy')
y_test = np.load('dataset/y_test.npy')
X_test_3d = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

rf_model = joblib.load('dataset/rf_model.pkl')
xgb_model = joblib.load('dataset/xgb_model.pkl')
cnn_lstm = load_model('dataset/cnn_lstm_model.keras')

models = {
    "Random Forest": (rf_model, X_test, False),
    "XGBoost": (xgb_model, X_test, False),
    "Hybrid CNN-LSTM": (cnn_lstm, X_test_3d, True)
}

print(f"\n--- MODEL EVALUATION RESULTS (Test Set: {len(y_test):,} Flows) ---")
plt.figure(figsize=(8, 6))

for name, (model, data, is_dl) in models.items():
    start_time = time.time()
    if is_dl:
        probs = model.predict(data, batch_size=512, verbose=0).flatten()
        preds = (probs > 0.5).astype(int)
    else:
        preds = model.predict(data)
        probs = model.predict_proba(data)[:, 1]
    
    total_time_ms = (time.time() - start_time) * 1000
    latency_per_packet = total_time_ms / len(data)

    acc = accuracy_score(y_test, preds) * 100
    prec = precision_score(y_test, preds) * 100
    rec = recall_score(y_test, preds) * 100
    f1 = f1_score(y_test, preds) * 100

    print(f"\n[{name}]")
    print(f"Accuracy : {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall   : {rec:.2f}%")
    print(f"F1-Score : {f1:.2f}%")
    print(f"Detection Latency: {latency_per_packet:.4f} ms/flow")

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.4f})')

    if name == "Hybrid CNN-LSTM":
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'DDoS'], yticklabels=['Normal', 'DDoS'])
        plt.title('Confusion Matrix - Hybrid CNN-LSTM (20,000 Test Flows)')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        plt.close()

plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison (100,000 SDN Dataset)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300)
print("\nSaved updated 'roc_curve.png' and 'confusion_matrix.png'!")