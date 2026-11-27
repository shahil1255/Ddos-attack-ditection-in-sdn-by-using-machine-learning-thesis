import os
import glob
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Input

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

output_dir = "thesis_defense_graphs"
os.makedirs(output_dir, exist_ok=True)

def load_and_clean_df(df, sample_limit=60000):
    df.columns = df.columns.str.strip()
    drop_cols = ['Flow ID', 'Src IP', 'Dst IP', 'src', 'dst', 'Timestamp', 'dt', 'Dataset_Source']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    label_col = 'Label' if 'Label' in df.columns else df.columns[-1]
    df['Target'] = df[label_col].astype(str).str.strip().apply(
        lambda x: 0 if x.upper() in ['BENIGN', 'NORMAL', '0'] else 1
    )
    if label_col != 'Target':
        df = df.drop(columns=[label_col])

    if len(df) > sample_limit:
        df = df.sample(n=sample_limit, random_state=42)

    y = df['Target'].values
    X = pd.get_dummies(df.drop(columns=['Target']), drop_first=True)

    rf_sel = RandomForestClassifier(n_estimators=40, max_depth=14, random_state=42, n_jobs=-1)
    rf_sel.fit(X, y)
    importances = pd.Series(rf_sel.feature_importances_, index=X.columns)
    top_20 = importances.nlargest(20).index.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[top_20])
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test, importances.nlargest(15)

def run_models(dataset_name, df):
    print(f"Processing & Training on: {dataset_name}...")
    X_train, X_test, y_train, y_test, top_15_imp = load_and_clean_df(df)
    metrics_list = []
    roc_data = {}
    cms = {}

    # 1. Random Forest
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=120, max_depth=18, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    train_t = time.time() - t0
    t1 = time.time()
    pred_rf = rf.predict(X_test)
    prob_rf = rf.predict_proba(X_test)[:, 1]
    lat_rf = ((time.time() - t1) / len(X_test)) * 1000
    metrics_list.append({
        'Dataset': dataset_name, 'Model': 'Random Forest',
        'Accuracy': accuracy_score(y_test, pred_rf) * 100,
        'Precision': precision_score(y_test, pred_rf) * 100,
        'Recall': recall_score(y_test, pred_rf) * 100,
        'F1-Score': f1_score(y_test, pred_rf) * 100,
        'Train_Time(s)': round(train_t, 3),
        'Latency(ms)': round(lat_rf, 4)
    })
    roc_data['Random Forest'] = roc_curve(y_test, prob_rf)
    cms['Random Forest'] = confusion_matrix(y_test, pred_rf)

    # 2. XGBoost
    t0 = time.time()
    xgb = XGBClassifier(n_estimators=120, max_depth=8, learning_rate=0.1, eval_metric='logloss', random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    train_t = time.time() - t0
    t1 = time.time()
    pred_xgb = xgb.predict(X_test)
    prob_xgb = xgb.predict_proba(X_test)[:, 1]
    lat_xgb = ((time.time() - t1) / len(X_test)) * 1000
    metrics_list.append({
        'Dataset': dataset_name, 'Model': 'XGBoost',
        'Accuracy': accuracy_score(y_test, pred_xgb) * 100,
        'Precision': precision_score(y_test, pred_xgb) * 100,
        'Recall': recall_score(y_test, pred_xgb) * 100,
        'F1-Score': f1_score(y_test, pred_xgb) * 100,
        'Train_Time(s)': round(train_t, 3),
        'Latency(ms)': round(lat_xgb, 4)
    })
    roc_data['XGBoost'] = roc_curve(y_test, prob_xgb)
    cms['XGBoost'] = confusion_matrix(y_test, pred_xgb)

    # 3. Hybrid CNN-LSTM
    X_tr_3d = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_te_3d = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    t0 = time.time()
    dl = Sequential([
        Input(shape=(X_train.shape[1], 1)),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2),
        LSTM(32),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    dl.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    dl.fit(X_tr_3d, y_train, epochs=6, batch_size=256, verbose=0)
    train_t = time.time() - t0
    t1 = time.time()
    prob_dl = dl.predict(X_te_3d, batch_size=512, verbose=0).flatten()
    pred_dl = (prob_dl > 0.5).astype(int)
    lat_dl = ((time.time() - t1) / len(X_test)) * 1000
    metrics_list.append({
        'Dataset': dataset_name, 'Model': 'Hybrid CNN-LSTM',
        'Accuracy': accuracy_score(y_test, pred_dl) * 100,
        'Precision': precision_score(y_test, pred_dl) * 100,
        'Recall': recall_score(y_test, pred_dl) * 100,
        'F1-Score': f1_score(y_test, pred_dl) * 100,
        'Train_Time(s)': round(train_t, 3),
        'Latency(ms)': round(lat_dl, 4)
    })
    roc_data['Hybrid CNN-LSTM'] = roc_curve(y_test, prob_dl)
    cms['Hybrid CNN-LSTM'] = confusion_matrix(y_test, pred_dl)

    return metrics_list, roc_data, cms, top_15_imp

all_metrics = []
real_roc, real_cms, real_imp = None, None, None

# Custom SDN Dataset
if os.path.exists('dataset/sdn_dataset.csv'):
    m_custom, _, _, _ = run_models("Custom SDN Dataset", pd.read_csv('dataset/sdn_dataset.csv'))
    all_metrics.extend(m_custom)

# Kaggle Real Benchmark Datasets
kaggle_dfs = []
for f in glob.glob('dataset/kaggle_all/*.*'):
    if f.endswith('.csv'):
        kaggle_dfs.append(pd.read_csv(f, nrows=25000, low_memory=False))
    elif f.endswith('.parquet'):
        temp = pd.read_parquet(f)
        kaggle_dfs.append(temp.sample(n=min(15000, len(temp)), random_state=42))

if kaggle_dfs:
    m_real, real_roc, real_cms, real_imp = run_models("Kaggle Real Benchmarks", pd.concat(kaggle_dfs, ignore_index=True))
    all_metrics.extend(m_real)

res_df = pd.DataFrame(all_metrics)
res_df.to_csv(f"{output_dir}/thesis_final_metrics_table.csv", index=False)

# --- GRAPH 1: Accuracy & F1-Score Bar Chart (Thesis Book Fig 4.1) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
colors = ['#1b4f72', '#d35400']

ax1 = res_df.pivot(index='Model', columns='Dataset', values='Accuracy').plot(
    kind='bar', ax=axes[0], color=colors, edgecolor='black', width=0.65
)
axes[0].set_title('Model Accuracy: Custom vs. Real-World SDN Data', fontsize=12, fontweight='bold', pad=12)
axes[0].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('')
axes[0].set_ylim(92, 101.5)
axes[0].tick_params(axis='x', rotation=0, labelsize=10)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)
for container in ax1.containers:
    ax1.bar_label(container, fmt='%.2f%%', fontsize=8.5, padding=3, fontweight='bold')

ax2 = res_df.pivot(index='Model', columns='Dataset', values='F1-Score').plot(
    kind='bar', ax=axes[1], color=['#117864', '#8e44ad'], edgecolor='black', width=0.65
)
axes[1].set_title('Model F1-Score: Custom vs. Real-World SDN Data', fontsize=12, fontweight='bold', pad=12)
axes[1].set_ylabel('F1-Score (%)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('')
axes[1].set_ylim(70, 102)
axes[1].tick_params(axis='x', rotation=0, labelsize=10)
axes[1].grid(axis='y', linestyle='--', alpha=0.5)
for container in ax2.containers:
    ax2.bar_label(container, fmt='%.2f%%', fontsize=8.5, padding=3, fontweight='bold')

plt.tight_layout()
plt.savefig(f"{output_dir}/Fig1_Accuracy_F1_Comparison.png", dpi=300)
plt.close()

# --- GRAPH 2: Training Time & Inference Latency (Thesis Book Fig 4.2) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

ax1 = res_df.pivot(index='Model', columns='Dataset', values='Train_Time(s)').plot(
    kind='bar', ax=axes[0], color=['#2e86c1', '#e67e22'], edgecolor='black', width=0.65
)
axes[0].set_title('Model Training Time Comparison (Lower is Better)', fontsize=12, fontweight='bold', pad=12)
axes[0].set_ylabel('Training Time (Seconds)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('')
axes[0].tick_params(axis='x', rotation=0, labelsize=10)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)
for container in ax1.containers:
    ax1.bar_label(container, fmt='%.2fs', fontsize=8.5, padding=3)

ax2 = res_df.pivot(index='Model', columns='Dataset', values='Latency(ms)').plot(
    kind='bar', ax=axes[1], color=['#27ae60', '#c0392b'], edgecolor='black', width=0.65
)
axes[1].set_title('Real-Time Detection Latency per Flow (Lower is Better)', fontsize=12, fontweight='bold', pad=12)
axes[1].set_ylabel('Detection Latency (ms / flow)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('')
axes[1].tick_params(axis='x', rotation=0, labelsize=10)
axes[1].grid(axis='y', linestyle='--', alpha=0.5)
for container in ax2.containers:
    ax2.bar_label(container, fmt='%.4f', fontsize=8.5, padding=3)

plt.tight_layout()
plt.savefig(f"{output_dir}/Fig2_Time_Latency_Comparison.png", dpi=300)
plt.close()

# --- GRAPH 3: Confusion Matrices on Real Kaggle Data (Thesis Book Fig 4.3) ---
if real_cms:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, (m_name, cm) in enumerate(real_cms.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
                    xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'],
                    annot_kws={"size": 12, "weight": "bold"})
        axes[idx].set_title(f'{m_name}\n(Real Benchmark Test Set)', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
        axes[idx].set_ylabel('True Label' if idx == 0 else '', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Fig3_Confusion_Matrices_RealData.png", dpi=300)
    plt.close()

# --- GRAPH 4: ROC-AUC Curve on Real Kaggle Data (Thesis Book Fig 4.4) ---
if real_roc:
    plt.figure(figsize=(7.5, 5.5))
    for m_name, (fpr, tpr, _) in real_roc.items():
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2.2, label=f'{m_name} (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1.2, linestyle='--')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel('False Positive Rate (FPR)', fontsize=11, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=11, fontweight='bold')
    plt.title('ROC-AUC Curve on Real-World SDN/Network Benchmark', fontsize=12, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/Fig4_ROC_AUC_Curve.png", dpi=300)
    plt.close()

# --- GRAPH 5: Top 15 Important SDN Features (Thesis Book Fig 4.5) ---
if real_imp is not None:
    plt.figure(figsize=(9, 5.5))
    real_imp.sort_values().plot(kind='barh', color='#2874a6', edgecolor='black')
    plt.title('Top 15 Most Discriminative Network Flow Features', fontsize=12, fontweight='bold')
    plt.xlabel('Feature Importance Score (Gini Importance)', fontsize=11, fontweight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/Fig5_Top15_Feature_Importance.png", dpi=300)
    plt.close()

print(f"\nALL THESIS GRAPHS GENERATED SUCCESSFULLY IN '{output_dir}/' FOLDER!")