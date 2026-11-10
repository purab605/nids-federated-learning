"""
Plain federated learning for the NSL-KDD autoencoder IDS — SELF-CONTAINED.

This version does NOT import from src/model.py and does NOT assume the
original network-ids-project folder layout. The model is defined inside this
file, and the data folder is found automatically (or you pass --data_dir).

It only needs three preprocessed files (produced earlier by src/preprocess.py):
    X_train_normal.npy, X_test.npy, y_test.npy

Put those in a folder named `data` next to this script, OR pass the path:

    python federated_plain.py
    python federated_plain.py --data_dir "C:/Users/Human/Documents/network-ids-project/data"
    python federated_plain.py --clients 5 --rounds 20 --local_epochs 3

Nothing extra: no FedProx, no quality weighting, no privacy add-ons. Just
split data across clients, train locally, average the weights each round.
"""

import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")


# ----------------------------------------------------------------------------
# Model (same architecture as Phase 1 src/model.py: 122->64->32->16->32->64->122)
# ----------------------------------------------------------------------------
def build_autoencoder(input_dim, encoding_dims=(64, 32, 16)):
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for dim in encoding_dims:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(0.1)(x)
    for dim in reversed(encoding_dims[:-1]):
        x = layers.Dense(dim, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)
    model = keras.Model(inputs, outputs, name="ids_autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


# ----------------------------------------------------------------------------
# Find the data folder
# ----------------------------------------------------------------------------
NEEDED = ["X_train_normal.npy", "X_test.npy", "y_test.npy"]


def find_data_dir(user_path):
    candidates = []
    if user_path:
        candidates.append(user_path)
    candidates += [
        os.path.join(os.getcwd(), "data"),
        os.path.join(HERE, "data"),
        os.path.join(HERE, "..", "data"),
        os.path.join(HERE, "..", "..", "network-ids-project", "data"),
    ]
    for c in candidates:
        if all(os.path.exists(os.path.join(c, f)) for f in NEEDED):
            return os.path.abspath(c)
    msg = [
        "Could not find the preprocessed data files.",
        f"Need these three files in one folder: {', '.join(NEEDED)}",
        "",
        "Fix it one of two ways:",
        "  1) make a folder called 'data' next to this script and copy the",
        "     three .npy files into it, OR",
        "  2) run with --data_dir pointing at the folder that has them, e.g.",
        '     python federated_plain.py --data_dir "C:/path/to/network-ids-project/data"',
        "",
        "Those .npy files are produced by running src/preprocess.py in the",
        "original project (they are not created by this script).",
        "",
        "Looked in:",
    ] + [f"  - {os.path.abspath(c)}" for c in candidates]
    raise SystemExit("\n".join(msg))


def reconstruction_error(model, X):
    recon = model.predict(X, batch_size=2048, verbose=0)
    return np.mean(np.square(X - recon), axis=1)


def average_weights(client_weights, client_sizes):
    """FedAvg: weighted average of each layer across clients."""
    total = float(sum(client_sizes))
    return [
        sum(cw[layer] * (n / total) for cw, n in zip(client_weights, client_sizes))
        for layer in range(len(client_weights[0]))
    ]


def score(model, client_data, X_test, y_test):
    thresholds = [np.percentile(reconstruction_error(model, X), 95) for X in client_data]
    threshold = float(np.mean(thresholds))
    errors = reconstruction_error(model, X_test)
    pred = (errors > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, errors)),
        "false_positive_rate": float(fp / (fp + tn)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "threshold": threshold,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None,
                    help="folder containing X_train_normal.npy, X_test.npy, y_test.npy")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    print(f"Using data from: {data_dir}\n")
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    input_dim = X_normal.shape[1]

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(X_normal))
    client_data = [X_normal[p] for p in np.array_split(idx, args.clients)]
    client_sizes = [len(X) for X in client_data]

    print(f"{args.clients} clients, {args.rounds} rounds, {args.local_epochs} local epochs")
    for i, n in enumerate(client_sizes):
        print(f"  client {i}: {n} normal training records")

    global_model = build_autoencoder(input_dim)
    local_model = build_autoencoder(input_dim)
    n_params = int(global_model.count_params())
    print(f"\nModel parameters: {n_params:,}  "
          f"({n_params * 4 / 1024:.1f} KiB per client update, float32)\n")

    global_weights = global_model.get_weights()
    history = []
    start = time.time()

    for rnd in range(1, args.rounds + 1):
        client_weights = []
        for X in client_data:
            local_model.set_weights(global_weights)
            local_model.fit(X, X, epochs=args.local_epochs,
                            batch_size=args.batch_size, verbose=0)
            client_weights.append(local_model.get_weights())

        global_weights = average_weights(client_weights, client_sizes)
        global_model.set_weights(global_weights)

        m = score(global_model, client_data, X_test, y_test)
        m["round"] = rnd
        history.append(m)
        print(f"Round {rnd:>2}/{args.rounds} | accuracy {m['accuracy']:.4f} | "
              f"precision {m['precision']:.4f} | recall {m['recall']:.4f} | "
              f"F1 {m['f1']:.4f} | AUC {m['roc_auc']:.4f}")

    final = history[-1]
    print("\n===== Final global model (KDDTest+) =====")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate"]:
        print(f"{k:>22}: {final[k]:.4f}")
    print(f"{'confusion matrix':>22}: TP={final['tp']}  FP={final['fp']}  "
          f"TN={final['tn']}  FN={final['fn']}")
    print(f"{'parameters':>22}: {n_params:,}")
    print(f"{'training time':>22}: {time.time() - start:.0f}s")

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump({"config": vars(args), "parameters": n_params,
                   "final": final, "history": history}, f, indent=2)
    global_model.save(os.path.join(OUT_DIR, "global_model.keras"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rounds = [h["round"] for h in history]
        plt.figure(figsize=(7, 4))
        for key, label in [("accuracy", "Accuracy"), ("f1", "F1"),
                           ("recall", "Recall"), ("roc_auc", "ROC-AUC")]:
            plt.plot(rounds, [h[key] for h in history], marker="o", ms=3, label=label)
        plt.xlabel("Federated round")
        plt.ylabel("Score on KDDTest+")
        plt.title("Plain federated learning: global model per round")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "convergence.png"), dpi=150)
        plt.close()
    except ImportError:
        pass

    print(f"\nSaved to {OUT_DIR}: metrics.json, global_model.keras, convergence.png")


if __name__ == "__main__":
    main()
