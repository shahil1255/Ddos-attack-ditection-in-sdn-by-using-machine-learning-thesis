import os
import glob
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc, roc_auc_score
)
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Input

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

DATASET_DIR = "dataset"
GRAPH_DIR = "thesis_defense_graphs"
EXCEL_FILE = "Thesis_Complete_3Lakh_Report.xlsx"


def clean_old_outputs():
    """Automatically deletes old graphs and old Excel outputs before every run (keeps all .py scripts safe)."""
    print("Cleaning old graphs and Excel outputs...")
    if os.path.exists(GRAPH_DIR):
        shutil.rmtree(GRAPH_DIR, ignore_errors=True)
    for old_xlsx in glob.glob("*.xlsx"):
        try:
            os.remove(old_xlsx)
        except OSError:
            pass
    for old_png in glob.glob("*.png"):
        try:
            os.remove(old_png)
        except OSError:
            pass
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(GRAPH_DIR, exist_ok=True)
    print("  -> Old outputs cleared! Ready to generate fresh results.\n")


def generate_custom_sdn_datasets(samples_per_dataset=100000):
    print(f"Generating 3 Custom SDN DDoS CSV Datasets ({samples_per_dataset:,} rows each)...")
    np.random.seed(42)

    scenarios = [
        ("1. Volumetric DDoS (100k)", "dataset/custom_sdn_volumetric.csv", samples_per_dataset, 1.0, 0.05),
        ("2. Low-Rate DDoS (100k)", "dataset/custom_sdn_lowrate.csv", samples_per_dataset, 0.75, 0.12),
        ("3. Mixed Real-Time (100k)", "dataset/custom_sdn_mixed_realtime.csv", samples_per_dataset, 0.65, 0.22)
    ]

    overview_rows = []

    for label, filepath, n_samples, separation, noise_lvl in scenarios:
        n_half = n_samples // 2

        normal_data = {
            'Flow_Duration': np.random.exponential(scale=500000, size=n_half),
            'Tot_Fwd_Pkts': np.random.poisson(lam=18, size=n_half) + 1,
            'Tot_Bwd_Pkts': np.random.poisson(lam=15, size=n_half) + 1,
            'TotLen_Fwd_Pkts': np.random.normal(loc=1800, scale=600, size=n_half).clip(60, 15000),
            'TotLen_Bwd_Pkts': np.random.normal(loc=2200, scale=800, size=n_half).clip(60, 20000),
            'Fwd_Pkt_Len_Mean': np.random.normal(loc=110, scale=35, size=n_half).clip(40, 1500),
            'Bwd_Pkt_Len_Mean': np.random.normal(loc=140, scale=45, size=n_half).clip(40, 1500),
            'Flow_Bytes_s': np.random.normal(loc=12000, scale=4000, size=n_half).clip(100, 100000),
            'Flow_Pkts_s': np.random.normal(loc=85, scale=30, size=n_half).clip(1, 1000),
            'Flow_IAT_Mean': np.random.normal(loc=15000, scale=5000, size=n_half).clip(10, 200000),
            'SYN_Flag_Cnt': np.random.binomial(1, 0.15, size=n_half),
            'ACK_Flag_Cnt': np.random.binomial(1, 0.85, size=n_half),
            'PSH_Flag_Cnt': np.random.binomial(1, 0.40, size=n_half),
            'RST_Flag_Cnt': np.random.binomial(1, 0.05, size=n_half),
            'Packet_Entropy': np.random.normal(loc=0.78, scale=0.08 * (1 + noise_lvl), size=n_half).clip(0.1, 1.0),
            'Src_IP_Entropy': np.random.normal(loc=0.65, scale=0.09 * (1 + noise_lvl), size=n_half).clip(0.1, 1.0),
            'Port_Entropy': np.random.normal(loc=0.70, scale=0.08 * (1 + noise_lvl), size=n_half).clip(0.1, 1.0),
            'Switch_Table_Miss_Rate': np.random.normal(loc=0.04, scale=0.02 * (1 + noise_lvl), size=n_half).clip(0.0, 1.0),
            'Controller_Pkt_In_Rate': np.random.normal(loc=35, scale=15 * (1 + noise_lvl), size=n_half).clip(1, 500),
            'Avg_Pkt_Size': np.random.normal(loc=125, scale=30, size=n_half).clip(40, 1500),
            'Label': np.zeros(n_half, dtype=int)
        }

        attack_data = {
            'Flow_Duration': np.random.exponential(scale=120000 / separation, size=n_half),
            'Tot_Fwd_Pkts': np.random.poisson(lam=int(180 * separation), size=n_half) + 10,
            'Tot_Bwd_Pkts': np.random.poisson(lam=2, size=n_half),
            'TotLen_Fwd_Pkts': np.random.normal(loc=12000 * separation, scale=3500, size=n_half).clip(200, 90000),
            'TotLen_Bwd_Pkts': np.random.normal(loc=120, scale=80, size=n_half).clip(0, 2000),
            'Fwd_Pkt_Len_Mean': np.random.normal(loc=64, scale=15 * (1 + noise_lvl), size=n_half).clip(40, 500),
            'Bwd_Pkt_Len_Mean': np.random.normal(loc=45, scale=20, size=n_half).clip(0, 400),
            'Flow_Bytes_s': np.random.normal(loc=95000 * separation, scale=25000, size=n_half).clip(5000, 900000),
            'Flow_Pkts_s': np.random.normal(loc=1400 * separation, scale=400, size=n_half).clip(50, 20000),
            'Flow_IAT_Mean': np.random.normal(loc=900 / separation, scale=450 * (1 + noise_lvl), size=n_half).clip(1, 50000),
            'SYN_Flag_Cnt': np.random.binomial(1, 0.82, size=n_half),
            'ACK_Flag_Cnt': np.random.binomial(1, 0.18, size=n_half),
            'PSH_Flag_Cnt': np.random.binomial(1, 0.10, size=n_half),
            'RST_Flag_Cnt': np.random.binomial(1, 0.35, size=n_half),
            'Packet_Entropy': np.random.normal(loc=0.28 + (0.15 * noise_lvl), scale=0.10 * (1 + noise_lvl), size=n_half).clip(0.01, 0.95),
            'Src_IP_Entropy': np.random.normal(loc=0.92 - (0.08 * noise_lvl), scale=0.06 * (1 + noise_lvl), size=n_half).clip(0.1, 1.0),
            'Port_Entropy': np.random.normal(loc=0.22 + (0.12 * noise_lvl), scale=0.09 * (1 + noise_lvl), size=n_half).clip(0.01, 0.95),
            'Switch_Table_Miss_Rate': np.random.normal(loc=0.68 * separation, scale=0.14 * (1 + noise_lvl), size=n_half).clip(0.05, 1.0),
            'Controller_Pkt_In_Rate': np.random.normal(loc=850 * separation, scale=220 * (1 + noise_lvl), size=n_half).clip(40, 5000),
            'Avg_Pkt_Size': np.random.normal(loc=68, scale=18 * (1 + noise_lvl), size=n_half).clip(40, 800),
            'Label': np.ones(n_half, dtype=int)
        }

        df_combined = pd.concat([pd.DataFrame(normal_data), pd.DataFrame(attack_data)], ignore_index=True)
        df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)
        df_combined.to_csv(filepath, index=False)
        print(f"  -> Saved: {filepath} ({len(df_combined):,} rows, {df_combined.shape[1]} columns)")

        overview_rows.append({
            'Dataset Name': label,
            'CSV File Path': filepath,
            'Total Flows': len(df_combined),
            'Normal Flows (Label 0)': int((df_combined['Label'] == 0).sum()),
            'DDoS Attack Flows (Label 1)': int((df_combined['Label'] == 1).sum()),
            'Total Features': df_combined.shape[1] - 1,
            'Selected Top Features': 15,
            'Train Set (80%)': int(len(df_combined) * 0.8),
            'Test Set (20%)': int(len(df_combined) * 0.2)
        })

    return pd.DataFrame(overview_rows)


def prepare_data_zero_leakage(csv_path):
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = df['Label'].values
    X = df.drop(columns=['Label'])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf_sel = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=42, n_jobs=-1)
    rf_sel.fit(X_train_raw, y_train)
    importances = pd.Series(rf_sel.feature_importances_, index=X.columns)
    top_15 = importances.nlargest(15).index.tolist()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw[top_15])
    X_test = scaler.transform(X_test_raw[top_15])

    return X_train, X_test, y_train, y_test, importances.sort_values(ascending=False)


def evaluate_dataset(dataset_label, csv_path):
    print(f"\nRunning ML & DL models on: {dataset_label} ({csv_path})...")
    X_train, X_test, y_train, y_test, all_imp = prepare_data_zero_leakage(csv_path)
    metric_rows = []
    cm_rows = []
    roc_data = {}
    cms = {}

    def record_model(model_name, y_pred, y_prob, train_t, lat_ms):
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr_val = round((fp / (fp + tn)) * 100, 4)
        fnr_val = round((fn / (fn + tp)) * 100, 4)

        metric_rows.append({
            'Dataset': dataset_label,
            'CSV File': os.path.basename(csv_path),
            'Test Samples': len(y_test),
            'Model': model_name,
            'Accuracy (%)': round(accuracy_score(y_test, y_pred) * 100, 4),
            'Precision (%)': round(precision_score(y_test, y_pred) * 100, 4),
            'Recall (%)': round(recall_score(y_test, y_pred) * 100, 4),
            'F1-Score (%)': round(f1_score(y_test, y_pred) * 100, 4),
            'ROC-AUC Score': round(roc_auc_score(y_test, y_prob), 6),
            'Train Time (sec)': round(train_t, 3),
            'Detection Latency (ms/flow)': round(lat_ms, 5)
        })

        cm_rows.append({
            'Dataset': dataset_label,
            'Model': model_name,
            'True Negative (Normal Correct)': int(tn),
            'False Positive (False Alarm)': int(fp),
            'False Negative (Missed Attack)': int(fn),
            'True Positive (Attack Detected)': int(tp),
            'False Positive Rate (%)': fpr_val,
            'False Negative Rate (%)': fnr_val
        })

        roc_data[model_name] = roc_curve(y_test, y_prob)
        cms[model_name] = cm

    # 1. Random Forest
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    train_t = time.time() - t0
    t1 = time.time()
    pred_rf = rf.predict(X_test)
    prob_rf = rf.predict_proba(X_test)[:, 1]
    lat_rf = ((time.time() - t1) / len(X_test)) * 1000
    record_model('Random Forest', pred_rf, prob_rf, train_t, lat_rf)

    # 2. XGBoost
    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        eval_metric='logloss', random_state=42, n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    train_t = time.time() - t0
    t1 = time.time()
    pred_xgb = xgb.predict(X_test)
    prob_xgb = xgb.predict_proba(X_test)[:, 1]
    lat_xgb = ((time.time() - t1) / len(X_test)) * 1000
    record_model('XGBoost', pred_xgb, prob_xgb, train_t, lat_xgb)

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
    dl.fit(X_tr_3d, y_train, epochs=5, batch_size=256, verbose=0)
    train_t = time.time() - t0
    t1 = time.time()
    prob_dl = dl.predict(X_te_3d, batch_size=512, verbose=0).flatten()
    pred_dl = (prob_dl > 0.5).astype(int)
    lat_dl = ((time.time() - t1) / len(X_test)) * 1000
    record_model('Hybrid CNN-LSTM', pred_dl, prob_dl, train_t, lat_dl)

    feat_df = pd.DataFrame({
        'Dataset': dataset_label,
        'Rank': range(1, len(all_imp) + 1),
        'Feature Name': all_imp.index,
        'Gini Importance Score': np.round(all_imp.values, 6),
        'Selected in Top-15': ['Yes' if i < 15 else 'No' for i in range(len(all_imp))]
    })

    return pd.DataFrame(metric_rows), pd.DataFrame(cm_rows), feat_df, roc_data, cms, all_imp.nlargest(15)


def generate_graphs(master_df, mixed_roc, mixed_cms, mixed_imp):
    print("\nGenerating fresh 300 DPI thesis defense graphs...")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5))
    ax1 = master_df.pivot(index='Dataset', columns='Model', values='Accuracy (%)').plot(
        kind='bar', ax=axes[0], color=['#1b4f72', '#d35400', '#117864'], edgecolor='black', width=0.65
    )
    axes[0].set_title('Model Accuracy Across 3 Custom SDN Datasets (100k Flows Each)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('')
    axes[0].set_ylim(95, 101)
    axes[0].tick_params(axis='x', rotation=0, labelsize=10)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.3f%%', fontsize=8.5, padding=2, fontweight='bold')

    ax2 = master_df.pivot(index='Dataset', columns='Model', values='F1-Score (%)').plot(
        kind='bar', ax=axes[1], color=['#2874a6', '#e67e22', '#16a085'], edgecolor='black', width=0.65
    )
    axes[1].set_title('Model F1-Score Across 3 Custom SDN Datasets (100k Flows Each)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('F1-Score (%)', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].set_ylim(95, 101)
    axes[1].tick_params(axis='x', rotation=0, labelsize=10)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.3f%%', fontsize=8.5, padding=2, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/Fig1_Accuracy_F1_3Lakh.png", dpi=300)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    avg_perf = master_df.groupby('Model')[['Train Time (sec)', 'Detection Latency (ms/flow)']].mean()

    ax1 = avg_perf['Train Time (sec)'].plot(kind='bar', ax=axes[0], color=['#2e86c1', '#e67e22', '#8e44ad'], edgecolor='black', width=0.5)
    axes[0].set_title('Average Training Time (Lower is Better)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Seconds', fontsize=10, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=0)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.2fs', fontsize=9, padding=3, fontweight='bold')

    ax2 = avg_perf['Detection Latency (ms/flow)'].plot(kind='bar', ax=axes[1], color=['#27ae60', '#c0392b', '#2980b9'], edgecolor='black', width=0.5)
    axes[1].set_title('Average Detection Latency per Flow (Lower is Better)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('ms / flow', fontsize=10, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=0)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.5f', fontsize=9, padding=3, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/Fig2_Time_Latency_3Lakh.png", dpi=300)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, (m_name, cm) in enumerate(mixed_cms.items()):
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
            xticklabels=['Normal', 'DDoS Attack'], yticklabels=['Normal', 'DDoS Attack'],
            annot_kws={"size": 12, "weight": "bold"}
        )
        axes[idx].set_title(f'{m_name}\n(Mixed Real-Time 20k Test)', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
        axes[idx].set_ylabel('True Label' if idx == 0 else '', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/Fig3_Confusion_Matrices_3Lakh.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7.5, 5.5))
    for m_name, (fpr, tpr, _) in mixed_roc.items():
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2.2, label=f'{m_name} (AUC = {roc_auc:.5f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1.2, linestyle='--')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel('False Positive Rate (FPR)', fontsize=11, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=11, fontweight='bold')
    plt.title('ROC-AUC Curve (Mixed Real-Time 100k Dataset)', fontsize=12, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/Fig4_ROC_AUC_3Lakh.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5.5))
    mixed_imp.sort_values().plot(kind='barh', color='#2874a6', edgecolor='black')
    plt.title('Top 15 SDN Flow & Entropy Features Importance', fontsize=12, fontweight='bold')
    plt.xlabel('Feature Importance Score (Gini Importance)', fontsize=11, fontweight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/Fig5_Top15_SDN_Features_3Lakh.png", dpi=300)
    plt.close()


def main():
    print("=========================================================================")
    print("   SDN DDoS THESIS - AUTO-CLEAN & 3 LAKH FLOWS MULTI-SHEET REPORT        ")
    print("=========================================================================\n")

    # Step 0: Automatically delete old graphs & old Excel outputs
    clean_old_outputs()

    # Step 1: Generate 3 Custom CSV Files (100,000 rows each = 300,000 total flows)
    overview_df = generate_custom_sdn_datasets(samples_per_dataset=100000)

    custom_csvs = [
        ("1. Volumetric DDoS (100k)", "dataset/custom_sdn_volumetric.csv"),
        ("2. Low-Rate DDoS (100k)", "dataset/custom_sdn_lowrate.csv"),
        ("3. Mixed Real-Time (100k)", "dataset/custom_sdn_mixed_realtime.csv")
    ]

    all_metrics = []
    all_cms = []
    all_feats = []
    per_dataset_dfs = {}
    mixed_roc, mixed_cms, mixed_imp = None, None, None

    for label, path in custom_csvs:
        m_df, c_df, f_df, roc_d, cm_d, imp_d = evaluate_dataset(label, path)
        all_metrics.append(m_df)
        all_cms.append(c_df)
        all_feats.append(f_df)
        per_dataset_dfs[label] = m_df
        if "Mixed" in label:
            mixed_roc, mixed_cms, mixed_imp = roc_d, cm_d, imp_d

    master_metrics_df = pd.concat(all_metrics, ignore_index=True)
    master_cm_df = pd.concat(all_cms, ignore_index=True)
    master_feat_df = pd.concat(all_feats, ignore_index=True)
    pivot_acc = master_metrics_df.pivot(index='Model', columns='Dataset', values='Accuracy (%)').reset_index()

    avg_perf = master_metrics_df.groupby('Model')[['Accuracy (%)', 'F1-Score (%)', 'Train Time (sec)', 'Detection Latency (ms/flow)']].mean().reset_index()

    # Export 9-Sheet Thesis Excel Workbook
    with pd.ExcelWriter(EXCEL_FILE, engine='openpyxl') as writer:
        overview_df.to_excel(writer, sheet_name='1_Dataset_Overview', index=False)
        master_metrics_df.to_excel(writer, sheet_name='2_All_Models_Metrics', index=False)
        pivot_acc.to_excel(writer, sheet_name='3_Accuracy_Comparison', index=False)
        master_cm_df.to_excel(writer, sheet_name='4_Confusion_Matrices', index=False)
        master_feat_df.to_excel(writer, sheet_name='5_Feature_Importance', index=False)
        per_dataset_dfs["1. Volumetric DDoS (100k)"].to_excel(writer, sheet_name='6_Volumetric_100k_Res', index=False)
        per_dataset_dfs["2. Low-Rate DDoS (100k)"].to_excel(writer, sheet_name='7_LowRate_100k_Res', index=False)
        per_dataset_dfs["3. Mixed Real-Time (100k)"].to_excel(writer, sheet_name='8_Mixed_100k_Res', index=False)
        avg_perf.to_excel(writer, sheet_name='9_Overall_Model_Ranking', index=False)

        for sheetname in writer.sheets:
            ws = writer.sheets[sheetname]
            for col in ws.columns:
                max_len = max(len(str(cell.value or '')) for cell in col) + 4
                ws.column_dimensions[col[0].column_letter].width = max_len

    generate_graphs(master_metrics_df, mixed_roc, mixed_cms, mixed_imp)

    print("\n================ FINAL 3 LAKH FLOWS ACCURACY ================")
    print(pivot_acc.to_string(index=False))
    print("\n=============================================================")
    print(" Old Outputs Deleted       : Yes (Auto-Cleaned)")
    print(" 3 Custom CSVs (100k each) : dataset/custom_sdn_*.csv")
    print(f" 9-Sheet Excel Report      : {EXCEL_FILE}")
    print(f" 5 Fresh Thesis Graphs     : {GRAPH_DIR}/")
    print("=============================================================")


if __name__ == "__main__":
    main()