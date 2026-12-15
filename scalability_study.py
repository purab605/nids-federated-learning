"""
Scalability study: how does the federated IDS behave as the number of
participating organizations (clients) grows — 2, 5, 10, 20, 50?

Total normal-traffic data is fixed, so more clients means each client holds
proportionally LESS data. We use an even (IID) split so the ONLY thing
changing is the client count (no confounding heterogeneity), isolating the
scalability effect. We report final detection quality and training time.

Self-contained (model inline, data via --data_dir).

    python scalability_study.py --data_dir ./data
    python scalability_study.py --data_dir ./data --clients_list 2 5 10 20 50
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
OUT_DIR = os.path.join(HERE, "output_scalability")
NEEDED = ["X_train_normal.npy", "X_test.npy", "y_test.npy"]


def build_autoencoder(input_dim, encoding_dims=(64, 32, 16)):
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for d in encoding_dims:
        x = layers.Dense(d, activation="relu")(x)
        x = layers.Dropout(0.1)(x)
    for d in reversed(encoding_dims[:-1]):
        x = layers.Dense(d, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)
    m = keras.Model(inputs, out, name="ids_autoencoder")
    m.compile(optimizer="adam", loss="mse")
    return m


def find_data_dir(user_path):
    cands = [user_path] if user_path else []
    cands += [os.path.join(os.getcwd(), "data"), os.path.join(HERE, "data")]
    for c in cands:
        if c and all(os.path.exists(os.path.join(c, f)) for f in NEEDED):
            return os.path.abspath(c)
    raise SystemExit("Could not find data files (%s). Pass --data_dir." % ", ".join(NEEDED))


def recon_error(model, X):
    r = model.predict(X, batch_size=4096, verbose=0)
    return np.mean(np.square(X - r), axis=1)


def make_train_step(model, opt):
    @tf.function
    def step(x, global_vars, mu):
        with tf.GradientTape() as tape:
            recon = model(x, training=True)
            loss = tf.reduce_mean(tf.square(x - recon))
            if len(global_vars) > 0:
                prox = tf.add_n([tf.reduce_sum(tf.square(w - gw))
                                 for w, gw in zip(model.trainable_variables, global_vars)])
                loss = loss + (mu / 2.0) * prox
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def local_train(model, step_fn, global_weights, X, epochs, bs, mu, rng):
    model.set_weights(global_weights)
    gvars = [tf.constant(w) for w in model.get_weights()] if mu > 0 else []
    mu_t = tf.constant(mu, dtype=tf.float32)
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            step_fn(tf.convert_to_tensor(X[order[s:s + bs]], tf.float32), gvars, mu_t)
    return model.get_weights()


def aggregate(client_weights, agg_weights):
    w = np.asarray(agg_weights, float)
    w = w / w.sum()
    return [sum(cw[l] * wi for cw, wi in zip(client_weights, w))
            for l in range(len(client_weights[0]))]


def fedua_weights(losses, temp, eps=1e-6):
    s = 1.0 / (np.asarray(losses, float) + eps)
    z = s / temp
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def score(model, client_data, X_test, y_test):
    thr = float(np.mean([np.percentile(recon_error(model, X), 95) for X in client_data]))
    err = recon_error(model, X_test)
    pred = (err > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, err)),
    }


def partition_iid(X_normal, n_clients, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_normal))
    return [X_normal[p] for p in np.array_split(idx, n_clients)]


def run_strategy(cfg, client_data, X_test, y_test, input_dim, rounds, local_epochs, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_autoencoder(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))
    client_sizes = [len(X) for X in client_data]
    val = [X[: max(1, len(X) // 5)] for X in client_data]
    global_w = model.get_weights()
    for _ in range(rounds):
        cw, losses = [], []
        for X, Xval in zip(client_data, val):
            w = local_train(model, step_fn, global_w, X, local_epochs, bs, cfg.get("mu", 0.0), rng)
            cw.append(w)
            losses.append(float(np.mean(recon_error(model, Xval))))
        if cfg["agg"] == "size":
            aw = client_sizes
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        global_w = aggregate(cw, aw)
        model.set_weights(global_w)
    return score(model, client_data, X_test, y_test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--clients_list", type=int, nargs="+", default=[2, 5, 10, 20, 50])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    input_dim = X_normal.shape[1]
    total = len(X_normal)

    strategies = {
        "FedAvg":  {"agg": "size", "mu": 0.0},
        "FedProx": {"agg": "size", "mu": 0.01},
        "FedUA":   {"agg": "fedua", "mu": 0.0},
    }

    results, times = {}, {}
    for nc in args.clients_list:
        client_data = partition_iid(X_normal, nc, args.seed)
        per_client = total // nc
        results[nc], times[nc] = {}, {}
        for name, cfg in strategies.items():
            t0 = time.time()
            m = run_strategy(cfg, client_data, X_test, y_test, input_dim,
                             args.rounds, args.local_epochs, args.batch_size, args.seed)
            dt = time.time() - t0
            results[nc][name] = m
            times[nc][name] = dt
            print(f"[{nc:>2} clients ~{per_client:>5}/client] {name:>8} | "
                  f"F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f} acc {m['accuracy']:.4f} | {dt:.1f}s")
        print(f"  -> {nc} clients total {sum(times[nc].values()):.1f}s\n")

    with open(os.path.join(OUT_DIR, "scalability_study.json"), "w") as f:
        json.dump({"config": vars(args), "results": results, "times": times}, f, indent=2)

    # ---------------- plot (line charts vs client count) ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(strategies.keys())
    colors = {"FedAvg": "#888780", "FedProx": "#D85A30", "FedUA": "#534AB7"}
    ncs = args.clients_list
    xlab = [str(n) for n in ncs]
    x = np.arange(len(ncs))

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    def lines(axis, metric, title, ylim=None):
        for nm in names:
            vals = [results[nc][nm][metric] for nc in ncs]
            axis.plot(x, vals, marker="o", ms=6, color=colors[nm], label=nm)
            for xi, v in zip(x, vals):
                axis.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        axis.set_xticks(x); axis.set_xticklabels(xlab)
        axis.set_xlabel("number of clients (organizations)")
        axis.set_title(title); axis.grid(alpha=0.3)
        if ylim: axis.set_ylim(*ylim)
        axis.legend(fontsize=8)

    lines(ax[0], "f1", "Final F1 vs number of clients", (0, 1))
    lines(ax[1], "roc_auc", "Final ROC-AUC vs number of clients", (0.9, 0.97))

    for nm in names:
        vals = [times[nc][nm] for nc in ncs]
        ax[2].plot(x, vals, marker="o", ms=6, color=colors[nm], label=nm)
        for xi, v in zip(x, vals):
            ax[2].text(xi, v + max(vals) * 0.01, f"{v:.0f}s", ha="center", va="bottom", fontsize=7)
    ax[2].set_xticks(x); ax[2].set_xticklabels(xlab)
    ax[2].set_xlabel("number of clients (organizations)")
    ax[2].set_ylabel("seconds")
    ax[2].set_title(f"Training time vs clients ({args.rounds} rounds)")
    ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)

    fig.suptitle(f"Scalability: federated IDS as clients grow (IID split, {args.rounds} rounds, "
                 f"{total:,} normal records split across clients)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "scalability_study.png"), dpi=150)
    plt.close(fig)

    print("=" * 76)
    for nc in ncs:
        for nm in names:
            m = results[nc][nm]
            print(f"{nc:>2} clients | {nm:>8} | acc {m['accuracy']:.4f} prec {m['precision']:.4f} "
                  f"rec {m['recall']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f} | {times[nc][nm]:.1f}s")
    print("=" * 76)
    print(f"\nSaved to {OUT_DIR}: scalability_study.png, scalability_study.json")


if __name__ == "__main__":
    main()
