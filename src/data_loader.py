"""
data_loader.py
--------------
Loads and preprocesses the NSL-KDD dataset.
NSL-KDD is a classic cybersecurity dataset containing network traffic
labeled as normal or one of 4 attack types.

If you don't have the dataset, this script will generate a synthetic
version so you can still run everything and learn how it works.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os


# ─── Column names for NSL-KDD ─────────────────────────────────────────────────
NSL_KDD_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# Attack categories in NSL-KDD
ATTACK_TYPES = {
    'normal': 0,
    'dos': 1,      # Denial of Service
    'probe': 2,    # Probing/Scanning
    'r2l': 3,      # Remote to Local
    'u2r': 4,      # User to Root
}

# Mapping raw labels to attack categories
LABEL_MAP = {
    'normal': 'normal',
    'neptune': 'dos', 'back': 'dos', 'land': 'dos', 'pod': 'dos',
    'smurf': 'dos', 'teardrop': 'dos', 'apache2': 'dos', 'udpstorm': 'dos',
    'processtable': 'dos', 'worm': 'dos',
    'ipsweep': 'probe', 'nmap': 'probe', 'portsweep': 'probe', 'satan': 'probe',
    'mscan': 'probe', 'saint': 'probe',
    'ftp_write': 'r2l', 'guess_passwd': 'r2l', 'imap': 'r2l', 'multihop': 'r2l',
    'phf': 'r2l', 'spy': 'r2l', 'warezclient': 'r2l', 'warezmaster': 'r2l',
    'sendmail': 'r2l', 'named': 'r2l', 'snmpgetattack': 'r2l', 'snmpguess': 'r2l',
    'xlock': 'r2l', 'xsnoop': 'r2l', 'httptunnel': 'r2l',
    'buffer_overflow': 'u2r', 'loadmodule': 'u2r', 'perl': 'u2r', 'rootkit': 'u2r',
    'mailbomb': 'u2r', 'ps': 'u2r', 'sqlattack': 'u2r', 'xterm': 'u2r',
}


def generate_synthetic_data(n_samples=5000, random_state=42):
    """
    Generates a synthetic dataset that mimics NSL-KDD structure.
    Used when the real dataset is not available.
    Each sample has 41 features and a label (0=normal, 1=attack).
    """
    print("📊 Generating synthetic NSL-KDD-like dataset...")
    np.random.seed(random_state)

    n_features = 41
    n_normal = int(n_samples * 0.55)
    n_attack = n_samples - n_normal

    # Normal traffic: tighter distribution
    X_normal = np.random.randn(n_normal, n_features) * 0.5
    y_normal = np.zeros(n_normal)

    # Attack traffic: shifted distribution with more variance
    X_attack = np.random.randn(n_attack, n_features) * 1.5 + 1.0
    y_attack = np.ones(n_attack)

    X = np.vstack([X_normal, X_attack])
    y = np.concatenate([y_normal, y_attack])

    # Shuffle
    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]

    print(f"  ✅ Generated {n_samples} samples ({n_normal} normal, {n_attack} attack)")
    return X, y


def load_nsl_kdd(train_path=None, test_path=None):
    """
    Loads NSL-KDD from file paths, or generates synthetic data if not found.

    Args:
        train_path: path to KDDTrain+.txt
        test_path:  path to KDDTest+.txt

    Returns:
        X_train, X_test, y_train, y_test (as numpy arrays, scaled)
    """
    if train_path and os.path.exists(train_path):
        print(f"📂 Loading real NSL-KDD from {train_path}...")
        train_df = pd.read_csv(train_path, names=NSL_KDD_COLUMNS, sep='\t')
        test_df  = pd.read_csv(test_path,  names=NSL_KDD_COLUMNS, sep='\t')

        # Map labels to category → binary (normal=0, attack=1)
        def map_label(x):
            s = str(x).strip().lower()
            if s in ('nan', '', 'none'):
                return 'normal'
            return LABEL_MAP.get(s, 'dos')

        train_df['label'] = train_df['label'].map(map_label)
        train_df['label'] = (train_df['label'] != 'normal').astype(int)
        test_df['label'] = test_df['label'].map(map_label)
        test_df['label'] = (test_df['label'] != 'normal').astype(int)

        # Encode categorical columns
        cat_cols = ['protocol_type', 'service', 'flag']
        le = LabelEncoder()
        for col in cat_cols:
            combined = pd.concat([train_df[col], test_df[col]])
            le.fit(combined)
            train_df[col] = le.transform(train_df[col])
            test_df[col]  = le.transform(test_df[col])

        feature_cols = [c for c in NSL_KDD_COLUMNS if c not in ['label', 'difficulty']]
        X_train = train_df[feature_cols].values.astype(float)
        y_train = train_df['label'].values
        X_test  = test_df[feature_cols].values.astype(float)
        y_test  = test_df['label'].values

    else:
        print("⚠️  NSL-KDD files not found. Using synthetic data instead.")
        print("   (To use real data, download KDDTrain+.txt and KDDTest+.txt)")
        X, y = generate_synthetic_data(n_samples=6000)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

    # Scale features to zero mean, unit variance
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Attack rate (train): {y_train.mean():.1%}")

    return X_train, X_test, y_train, y_test, scaler
