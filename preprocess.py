"""
Preprocess NSL-KDD into the .npy files the federated scripts need.
SELF-CONTAINED: run this once, then run federated_plain.py / fedavg_variants.py.

It reads the two raw text files:
    KDDTrain+.txt
    KDDTest+.txt
and writes:
    X_train_normal.npy   (normal-only training data, for the autoencoder)
    X_train_all.npy      (all training data)
    y_train.npy
    X_test.npy
    y_test.npy
    scaler.pkl, feature_columns.pkl

Put KDDTrain+.txt and KDDTest+.txt in a folder (e.g. `data`) next to this
script, then run:

    python preprocess.py
    python preprocess.py --data_dir "C:/path/to/folder/with/the/txt/files"

The .npy files are written into that same folder.

Get the two raw files from the GitHub mirror if you don't have them:
    https://github.com/jmnwong/NSL-KDD-Dataset
(download KDDTrain+.txt and KDDTest+.txt).
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))

# Official NSL-KDD columns: 41 features + label + difficulty
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
NEEDED = ["KDDTrain+.txt", "KDDTest+.txt"]


def find_data_dir(user_path):
    candidates = []
    if user_path:
        candidates.append(user_path)
    candidates += [
        os.path.join(os.getcwd(), "data"),
        os.path.join(HERE, "data"),
        os.getcwd(),
        HERE,
        os.path.join(HERE, "..", "data"),
    ]
    for c in candidates:
        if all(os.path.exists(os.path.join(c, f)) for f in NEEDED):
            return os.path.abspath(c)
    raise SystemExit(
        "Could not find the raw NSL-KDD text files.\n"
        f"Need {', '.join(NEEDED)} in one folder.\n"
        "Put them in a 'data' folder next to this script, or pass --data_dir, e.g.\n"
        '  python preprocess.py --data_dir "C:/path/to/folder/with/the/txt/files"\n'
        "Download them from https://github.com/jmnwong/NSL-KDD-Dataset\n\nLooked in:\n"
        + "\n".join(f"  - {os.path.abspath(c)}" for c in candidates)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None,
                    help="folder with KDDTrain+.txt and KDDTest+.txt "
                         "(the .npy files are written here too)")
    args = ap.parse_args()

    data_dir = find_data_dir(args.data_dir)
    print(f"Using data folder: {data_dir}")

    train_df = pd.read_csv(os.path.join(data_dir, "KDDTrain+.txt"), names=COLUMNS)
    test_df = pd.read_csv(os.path.join(data_dir, "KDDTest+.txt"), names=COLUMNS)

    # keep the raw categorical labels (one-hot encoding below will consume them)
    raw_service = train_df["service"].to_numpy()
    raw_protocol = train_df["protocol_type"].to_numpy()

    # binary label: normal -> 0, any attack -> 1
    train_df["binary_label"] = (train_df["label"] != "normal").astype(int)
    test_df["binary_label"] = (test_df["label"] != "normal").astype(int)
    train_df = train_df.drop(columns=["difficulty", "label"])
    test_df = test_df.drop(columns=["difficulty", "label"])

    # one-hot encode categoricals, align train/test columns
    train_feat = pd.get_dummies(train_df, columns=CATEGORICAL_COLS)
    test_feat = pd.get_dummies(test_df, columns=CATEGORICAL_COLS)
    train_feat, test_feat = train_feat.align(test_feat, join="left", axis=1, fill_value=0)

    y_train = train_feat.pop("binary_label").values
    y_test = test_feat.pop("binary_label").values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_feat)
    X_test = scaler.transform(test_feat)
    X_train_normal = X_train[y_train == 0]

    assert X_train.shape[1] == X_test.shape[1], (
        f"column mismatch after align: {X_train.shape[1]} vs {X_test.shape[1]}")

    # Raw categorical labels for the NORMAL training rows, in the same order
    # as X_train_normal. Used for service-based (bank-vs-school) client splits.
    # (captured from the original frame before one-hot encoding)
    service_normal = raw_service[y_train == 0]
    protocol_normal = raw_protocol[y_train == 0]
    np.save(os.path.join(data_dir, "service_train_normal.npy"), service_normal)
    np.save(os.path.join(data_dir, "protocol_train_normal.npy"), protocol_normal)

    np.save(os.path.join(data_dir, "X_train_normal.npy"), X_train_normal)
    np.save(os.path.join(data_dir, "X_train_all.npy"), X_train)
    np.save(os.path.join(data_dir, "y_train.npy"), y_train)
    np.save(os.path.join(data_dir, "X_test.npy"), X_test)
    np.save(os.path.join(data_dir, "y_test.npy"), y_test)
    joblib.dump(scaler, os.path.join(data_dir, "scaler.pkl"))
    joblib.dump(list(train_feat.columns), os.path.join(data_dir, "feature_columns.pkl"))

    print(f"Train (all): {X_train.shape}, normal-only: {X_train_normal.shape}")
    print(f"Test: {X_test.shape}, test attack ratio: {y_test.mean():.2%}")
    print(f"\nSaved .npy files to: {data_dir}")
    print("You can now run: python federated_plain.py --data_dir \"%s\"" % data_dir)


if __name__ == "__main__":
    main()
