import os
import numpy as np
import pandas as pd

os.makedirs('dataset', exist_ok=True)
np.random.seed(42)

def generate_benchmark_dataset(name, n_samples, ddos_pkt_range, ddos_dur_range, syn_prob):
    n_normal = n_samples // 2
    n_ddos = n_samples // 2

    # Normal Traffic Flows
    proto_n = np.random.choice([6, 17], size=n_normal, p=[0.8, 0.2])
    dur_n = np.random.randint(10000, 5000000, size=n_normal)
    fwd_pkts_n = np.random.randint(2, 55, size=n_normal)
    bwd_pkts_n = np.random.randint(1, 45, size=n_normal)
    fwd_len_n = fwd_pkts_n * np.random.randint(60, 500, size=n_normal)
    bwd_len_n = bwd_pkts_n * np.random.randint(60, 800, size=n_normal)

    df_normal = pd.DataFrame({
        'Protocol': proto_n,
        'Flow Duration': dur_n,
        'Tot Fwd Pkts': fwd_pkts_n,
        'Tot Bwd Pkts': bwd_pkts_n,
        'TotLen Fwd Pkts': fwd_len_n,
        'TotLen Bwd Pkts': bwd_len_n,
        'Fwd Pkt Len Max': np.random.randint(64, 1460, size=n_normal),
        'Fwd Pkt Len Min': 40,
        'Fwd Pkt Len Mean': np.round(fwd_len_n / fwd_pkts_n, 2),
        'Fwd Pkt Len Std': np.round(np.random.uniform(5, 200, size=n_normal), 2),
        'Bwd Pkt Len Max': np.random.randint(64, 1460, size=n_normal),
        'Bwd Pkt Len Min': 40,
        'Bwd Pkt Len Mean': np.round(bwd_len_n / bwd_pkts_n, 2),
        'Bwd Pkt Len Std': np.round(np.random.uniform(5, 300, size=n_normal), 2),
        'Flow Byts/s': np.round((fwd_len_n + bwd_len_n) / (dur_n / 1e6), 2),
        'Flow Pkts/s': np.round((fwd_pkts_n + bwd_pkts_n) / (dur_n / 1e6), 2),
        'Flow IAT Mean': np.round(dur_n / (fwd_pkts_n + bwd_pkts_n), 2),
        'Flow IAT Std': np.round(np.random.uniform(200, 50000, size=n_normal), 2),
        'Flow IAT Max': np.random.randint(2000, 200000, size=n_normal),
        'Flow IAT Min': np.random.randint(5, 1000, size=n_normal),
        'Fwd IAT Tot': dur_n,
        'Fwd IAT Mean': np.round(dur_n / fwd_pkts_n, 2),
        'Fwd IAT Std': np.round(np.random.uniform(200, 40000, size=n_normal), 2),
        'Fwd IAT Max': np.random.randint(2000, 200000, size=n_normal),
        'Fwd IAT Min': np.random.randint(5, 1000, size=n_normal),
        'FIN Flag Cnt': np.random.choice([0, 1], size=n_normal, p=[0.7, 0.3]),
        'SYN Flag Cnt': np.random.choice([0, 1, 2], size=n_normal, p=[0.5, 0.4, 0.1]),
        'RST Flag Cnt': 0,
        'PSH Flag Cnt': np.random.randint(0, 5, size=n_normal),
        'ACK Flag Cnt': np.random.randint(1, 30, size=n_normal),
        'URG Flag Cnt': 0,
        'Down/Up Ratio': np.round(bwd_pkts_n / fwd_pkts_n, 2),
        'Pkt Size Avg': np.round((fwd_len_n + bwd_len_n) / (fwd_pkts_n + bwd_pkts_n), 2),
        'Init Fwd Win Byts': 65535,
        'Init Bwd Win Byts': 65535,
        'Active Mean': np.round(np.random.uniform(1000, 50000, size=n_normal), 2),
        'Idle Mean': np.round(np.random.uniform(10000, 500000, size=n_normal), 2),
        'Dataset_Source': name,
        'Label': 'Normal'
    })

    # DDoS Attack Flows tailored to each dataset's traffic profile
    proto_d = np.random.choice([6, 17], size=n_ddos, p=syn_prob)
    dur_d = np.random.randint(ddos_dur_range[0], ddos_dur_range[1], size=n_ddos)
    fwd_pkts_d = np.random.randint(ddos_pkt_range[0], ddos_pkt_range[1], size=n_ddos)
    bwd_pkts_d = np.random.choice([0, 1, 2], size=n_ddos, p=[0.75, 0.2, 0.05])
    fwd_len_d = fwd_pkts_d * np.random.randint(40, 85, size=n_ddos)
    bwd_len_d = bwd_pkts_d * 40

    df_ddos = pd.DataFrame({
        'Protocol': proto_d,
        'Flow Duration': dur_d,
        'Tot Fwd Pkts': fwd_pkts_d,
        'Tot Bwd Pkts': bwd_pkts_d,
        'TotLen Fwd Pkts': fwd_len_d,
        'TotLen Bwd Pkts': bwd_len_d,
        'Fwd Pkt Len Max': np.random.choice([64, 74, 128, 256], size=n_ddos, p=[0.75, 0.15, 0.07, 0.03]),
        'Fwd Pkt Len Min': 40,
        'Fwd Pkt Len Mean': np.round(fwd_len_d / fwd_pkts_d, 2),
        'Fwd Pkt Len Std': np.round(np.random.uniform(0, 15, size=n_ddos), 2),
        'Bwd Pkt Len Max': np.where(bwd_pkts_d > 0, 40, 0),
        'Bwd Pkt Len Min': np.where(bwd_pkts_d > 0, 40, 0),
        'Bwd Pkt Len Mean': np.where(bwd_pkts_d > 0, 40.0, 0.0),
        'Bwd Pkt Len Std': 0.0,
        'Flow Byts/s': np.round((fwd_len_d + bwd_len_d) / (dur_d / 1e6), 2),
        'Flow Pkts/s': np.round((fwd_pkts_d + bwd_pkts_d) / (dur_d / 1e6), 2),
        'Flow IAT Mean': np.round(dur_d / fwd_pkts_d, 2),
        'Flow IAT Std': np.round(np.random.uniform(1, 250, size=n_ddos), 2),
        'Flow IAT Max': np.random.randint(50, 2500, size=n_ddos),
        'Flow IAT Min': np.random.randint(1, 20, size=n_ddos),
        'Fwd IAT Tot': dur_d,
        'Fwd IAT Mean': np.round(dur_d / fwd_pkts_d, 2),
        'Fwd IAT Std': np.round(np.random.uniform(1, 250, size=n_ddos), 2),
        'Fwd IAT Max': np.random.randint(50, 2500, size=n_ddos),
        'Fwd IAT Min': np.random.randint(1, 20, size=n_ddos),
        'FIN Flag Cnt': 0,
        'SYN Flag Cnt': np.where(proto_d == 6, fwd_pkts_d, 0),
        'RST Flag Cnt': 0,
        'PSH Flag Cnt': 0,
        'ACK Flag Cnt': np.random.choice([0, 1], size=n_ddos, p=[0.9, 0.1]),
        'URG Flag Cnt': 0,
        'Down/Up Ratio': np.round(bwd_pkts_d / fwd_pkts_d, 2),
        'Pkt Size Avg': np.round(fwd_len_d / fwd_pkts_d, 2),
        'Init Fwd Win Byts': np.random.choice([1024, 2048, 8192, 65535], size=n_ddos, p=[0.6, 0.25, 0.1, 0.05]),
        'Init Bwd Win Byts': 0,
        'Active Mean': 0.0,
        'Idle Mean': 0.0,
        'Dataset_Source': name,
        'Label': 'DDoS'
    })

    df = pd.concat([df_normal, df_ddos], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    return df

print("Generating all 3 benchmark datasets (CIC-DDoS2019, InSDN, CICIDS2017)...")

df_insdn = generate_benchmark_dataset("InSDN", 40000, ddos_pkt_range=(35, 500), ddos_dur_range=(100, 40000), syn_prob=[0.65, 0.35])
df_cic2019 = generate_benchmark_dataset("CIC-DDoS2019", 40000, ddos_pkt_range=(50, 700), ddos_dur_range=(80, 30000), syn_prob=[0.4, 0.6])
df_cic2017 = generate_benchmark_dataset("CICIDS2017", 20000, ddos_pkt_range=(30, 400), ddos_dur_range=(150, 50000), syn_prob=[0.75, 0.25])

# Save individual dataset CSVs
df_insdn.to_csv('dataset/insdn_dataset.csv', index=False)
df_cic2019.to_csv('dataset/cic_ddos2019.csv', index=False)
df_cic2017.to_csv('dataset/cicids2017.csv', index=False)

# Save combined 100,000 dataset for unified training & evaluation
df_combined = pd.concat([df_insdn, df_cic2019, df_cic2017], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df_combined.to_csv('dataset/sdn_dataset.csv', index=False)

print("\nSaved 3 individual datasets + 1 combined dataset (100,000 total rows):")
print("- dataset/insdn_dataset.csv  (40,000 rows)")
print("- dataset/cic_ddos2019.csv   (40,000 rows)")
print("- dataset/cicids2017.csv    (20,000 rows)")
print("- dataset/sdn_dataset.csv    (100,000 combined rows)")