import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

print("Loading 100,000 combined SDN dataset (InSDN, CIC-DDoS2019, CICIDS2017)...")
df = pd.read_csv('dataset/sdn_dataset.csv')
df = df.replace([np.inf, -np.inf], np.nan).dropna()

drop_cols = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp', 'Dataset_Source']
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

label_col = 'Label'
le = LabelEncoder()
df[label_col] = le.fit_transform(df[label_col])

X = df.drop(columns=[label_col])
y = df[label_col]

print("Selecting top 20 important features...")
rf_selector = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
rf_selector.fit(X, y)

importances = pd.Series(rf_selector.feature_importances_, index=X.columns)
top_20_features = importances.nlargest(20).index.tolist()
print("Top 20 Features:", top_20_features)

X_selected = X[top_20_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

np.save('dataset/X_train.npy', X_train)
np.save('dataset/X_test.npy', X_test)
np.save('dataset/y_train.npy', y_train)
np.save('dataset/y_test.npy', y_test)

print(f"Preprocessing complete! Train: {len(X_train):,}, Test: {len(X_test):,}")