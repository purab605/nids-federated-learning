"""
Compute-tier study: simulate bank nodes with UNEQUAL computational power and
show how FedUA responds.

Each client is given a compute tier = how many local epochs it can afford per
round (a strong HQ node trains many epochs; a weak edge/ATM node trains few).
Weak nodes end up undertrained -> higher local loss -> and FedUA's loss-aware
weighting automatically gives them LESS influence, while plain FedAvg weights
them by data size regardless of how undertrained they are.

Default (service / bank-vs-school split, 5 clients):
    --compute_tiers 5 5 3 1 1
      client 0 (web)    : 5 epochs  (HQ data center)
      client 1 (mail)   : 5 epochs  (HQ data center)
      client 2 (remote) : 3 epochs  (regional branch)
      client 3 (infra)  : 1 epoch   (weak edge node)
      client 4 (other)  : 1 epoch   (weak edge node)

Outputs a 3-panel figure: final scores per strategy, F1 per round, and
FedUA vs FedAvg aggregation weight per client (the mechanism).

    python compute_tier_study.py --data_dir ./data
    python compute_tier_study.py --data_dir ./data --compute_tiers 5 5 3 1 1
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
OUT_DIR = os.path.join(HERE, "output_compute")
NEEDED = ["X_train_normal.npy", "X_test.npy", "y_test.npy", "service_train_normal.npy"]

SERVICE_GROUPS = {
    "web":    ["http", "http_443", "http_8001", "http_2784"],
    "mail":   ["smtp", "pop_3", "pop_2", "imap4", "nntp"],
    "remote": ["telnet", "ftp", "ftp_data", "login", "shell", "rlogin", "rsh", "exec", "ssh"],
    "infra":  ["domain", "domain_u", "ntp_u", "dns"],
    "other":  [],
}
GROUP_NAMES = list(SERVICE_GROUPS.keys())
_SVC2GROUP = {s: g for g, svcs in SERVICE_GROUPS.items() for s in svcs}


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


def partition_service(X_normal, services, n_clients, skew, seed):
    rng = np.random.default_rng(seed)
    groups = np.array([_SVC2GROUP.get(s, "other") for s in services])
    group_to_client = {g: i % n_clients for i, g in enumerate(GROUP_NAMES)}
    client_rows = [[] for _ in range(n_clients)]
    for g in GROUP_NAMES:
        rows = np.where(groups == g)[0]
        if len(rows) == 0:
            continue
        rng.shuffle(rows)
        n_sig = int(skew * len(rows))
        client_rows[group_to_client[g]].extend(rows[:n_sig].tolist())
        for j, r in enumerate(rows[n_sig:]):
            client_rows[j % n_clients].append(int(r))
    out = []
    for c in range(n_clients):
        rows = np.array(client_rows[c], dtype=int)
        rng.shuffle(rows)
        out.append(X_normal[rows])
    return out


def run_strategy(cfg, client_data, X_test, y_test, input_dim, rounds,
                 epochs_per_client, bs, seed):
    """epochs_per_client: list, one local-epoch budget per client (the compute tier)."""
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_autoencoder(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))
    client_sizes = [len(X) for X in client_data]
    val = [X[: max(1, len(X) // 5)] for X in client_data]
    global_w = model.get_weights()

    f1_hist = []
    weight_hist = []  # per-round aggregation weights actually used
    for _ in range(rounds):
        cw, losses = [], []
        for X, Xval, ep in zip(client_data, val, epochs_per_client):
            w = local_train(model, step_fn, global_w, X, ep, bs, cfg.get("mu", 0.0), rng)
            cw.append(w)
            losses.append(float(np.mean(recon_error(model, Xval))))
        if cfg["agg"] == "size":
            aw = np.asarray(client_sizes, float)
            aw = aw / aw.sum()
        else:  # fedua
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        weight_hist.append(aw)
        global_w = aggregate(cw, aw)
        model.set_weights(global_w)
        f1_hist.append(score(model, client_data, X_test, y_test)["f1"])

    final = score(model, client_data, X_test, y_test)
    final["f1_hist"] = f1_hist
    final["mean_client_weight"] = np.mean(np.asarray(weight_hist), axis=0).tolist()
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--compute_tiers", type=int, nargs="+", default=[5, 5, 3, 1, 1],
                    help="local epochs per client (one per client) = its compute tier")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--skew", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if len(args.compute_tiers) != args.clients:
        raise SystemExit(f"--compute_tiers must have {args.clients} values "
                         f"(one per client), got {len(args.compute_tiers)}.")

    data_dir = find_data_dir(args.data_dir)
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    services = np.load(os.path.join(data_dir, "service_train_normal.npy"), allow_pickle=True)
    input_dim = X_normal.shape[1]
    client_data = partition_service(X_normal, services, args.clients, args.skew, args.seed)
    sizes = [len(X) for X in client_data]
    sig = [GROUP_NAMES[i % len(GROUP_NAMES)] for i in range(args.clients)]

    print("Compute-tier setup (service split):")
    for c in range(args.clients):
        tier = "HQ" if args.compute_tiers[c] >= 5 else ("branch" if args.compute_tiers[c] >= 3 else "edge")
        print(f"  client {c} [{sig[c]:>6}] : {args.compute_tiers[c]} local epochs  "
              f"({tier}), {sizes[c]} records")
    print()

    strategies = {
        "FedAvg":  {"agg": "size", "mu": 0.0},
        "FedProx": {"agg": "size", "mu": 0.01},
        "FedUA":   {"agg": "fedua", "mu": 0.0},
    }
    results, times = {}, {}
    for name, cfg in strategies.items():
        t0 = time.time()
        results[name] = run_strategy(cfg, client_data, X_test, y_test, input_dim,
                                     args.rounds, args.compute_tiers, args.batch_size, args.seed)
        times[name] = time.time() - t0
        m = results[name]
        print(f"[{name:>8}] F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f} acc {m['accuracy']:.4f} "
              f"prec {m['precision']:.4f} rec {m['recall']:.4f} | {times[name]:.1f}s")

    with open(os.path.join(OUT_DIR, "compute_tier.json"), "w") as f:
        json.dump({"config": vars(args), "sizes": sizes, "signatures": sig,
                   "results": results, "times": times}, f, indent=2)

    # ---------------- plot ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(strategies.keys())
    colors = {"FedAvg": "#888780", "FedProx": "#D85A30", "FedUA": "#534AB7"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))

    # Panel 1: final scores
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics)); width = 0.25
    for i, nm in enumerate(names):
        vals = [results[nm][m] for m in metrics]
        bars = ax[0].bar(x + (i - 1) * width, vals, width, label=nm, color=colors[nm])
        for b, v in zip(bars, vals):
            ax[0].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}",
                       ha="center", va="bottom", fontsize=7)
    ax[0].set_xticks(x); ax[0].set_xticklabels(metrics, rotation=25, ha="right", fontsize=9)
    ax[0].set_ylim(0, 1); ax[0].set_title("Final scores under compute heterogeneity")
    ax[0].grid(alpha=0.3, axis="y"); ax[0].legend(fontsize=8)

    # Panel 2: F1 per round
    for nm in names:
        h = results[nm]["f1_hist"]
        ax[1].plot(range(1, len(h) + 1), h, marker="o", ms=3, color=colors[nm], label=nm)
    ax[1].set_xlabel("federated round"); ax[1].set_ylabel("F1 (KDDTest+)")
    ax[1].set_title("F1 per round"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)

    # Panel 3: aggregation weight per client — FedAvg (size) vs FedUA (loss-aware)
    cx = np.arange(args.clients)
    fedavg_w = results["FedAvg"]["mean_client_weight"]
    fedua_w = results["FedUA"]["mean_client_weight"]
    ax[2].bar(cx - 0.2, fedavg_w, 0.4, label="FedAvg (by data size)", color="#888780")
    ax[2].bar(cx + 0.2, fedua_w, 0.4, label="FedUA (loss-aware)", color="#534AB7")
    ax[2].set_xticks(cx)
    ax[2].set_xticklabels([f"c{c}\n{sig[c]}\n{args.compute_tiers[c]} ep"
                           for c in range(args.clients)], fontsize=8)
    ax[2].set_ylabel("mean aggregation weight")
    ax[2].set_title("Who the server trusts (weight per client)")
    ax[2].grid(alpha=0.3, axis="y"); ax[2].legend(fontsize=8)
    for c in cx:
        ax[2].text(c - 0.2, fedavg_w[c] + 0.005, f"{fedavg_w[c]:.2f}", ha="center", va="bottom", fontsize=7)
        ax[2].text(c + 0.2, fedua_w[c] + 0.005, f"{fedua_w[c]:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Compute heterogeneity: weak nodes train fewer epochs — FedUA down-weights them",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "compute_tier.png"), dpi=150)
    plt.close(fig)

    print("\nMean aggregation weight per client (epochs in brackets):")
    for c in range(args.clients):
        print(f"  client {c} [{sig[c]:>6}, {args.compute_tiers[c]} ep]: "
              f"FedAvg {fedavg_w[c]:.3f}  ->  FedUA {fedua_w[c]:.3f}")
    print(f"\nSaved to {OUT_DIR}: compute_tier.png, compute_tier.json")


if __name__ == "__main__":
    main()
