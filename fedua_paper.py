"""
FedUA: the loss-aware client aggregation method from

    Wang et al., "Uncertainty-Aware Expert Activation for Heterogeneous
    Federated Multimodal Emotion Recognition" (IEEE TMC, 2026)

applied to the NSL-KDD autoencoder IDS, and compared against FedAvg and
FedProx on one graph.

WHAT FROM THE PAPER IS IMPLEMENTED (and what is NOT)
---------------------------------------------------
The paper's full system (UA-MoE) is built for MULTIMODAL emotion recognition
on edge devices: a Mixture-of-Experts with per-modality routing, a FLOPs
budget, and uncertainty estimated from disagreement BETWEEN experts. None of
that maps onto a single-autoencoder, single-modality tabular IDS, so it is
deliberately NOT reproduced here.

What DOES transfer is the paper's federated AGGREGATION rule (its Eqs. 1-3),
which is independent of the task:

    s_c = 1 / (L_c + eps)                     # inverse-loss "quality" score
    w_c = exp(s_c / T) / sum_c' exp(s_c'/T)   # temperature-softmax weights
    theta_global = sum_c  w_c * theta_c        # weighted aggregation

Clients whose local model fits their own data well (low loss L_c) get a
larger say in the global model, instead of being weighted purely by how much
data they hold (which is what plain FedAvg does). This is the paper's
"uncertainty/quality-aware" weighting, hence FedUA.

Three strategies are compared:
  * FedAvg  - weights clients by number of records (McMahan 2017) [baseline]
  * FedProx - FedAvg + proximal term (Li 2020)                   [reference]
  * FedUA   - the paper's inverse-loss temperature-softmax weighting

Because loss-aware weighting only differs from size-weighting when clients
are DISSIMILAR, the default split is heterogeneous (non-IID): clients get
unequal amounts of normal traffic, so their local losses differ and the
reweighting actually matters. Use --partition iid to see that, under an even
split, FedUA and FedAvg nearly coincide (expected).

SELF-CONTAINED: model defined inline, data folder auto-found or via --data_dir.
Needs X_train_normal.npy, X_test.npy, y_test.npy (from preprocess.py).

    python fedua_paper.py
    python fedua_paper.py --data_dir "C:/path/to/data" --rounds 25
    python fedua_paper.py --partition iid
    python fedua_paper.py --temp 0.5     # softmax temperature (lower = sharper)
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
OUT_DIR = os.path.join(HERE, "output_fedua")
NEEDED = ["X_train_normal.npy", "X_test.npy", "y_test.npy"]

# Service -> organization-type group, for the "bank vs school" (service) split.
# Each client is given one group as its signature traffic. Services not listed
# fall into "other" (NSL-KDD's 'private', 'eco_i', 'finger', etc. land here).
SERVICE_GROUPS = {
    "web":    ["http", "http_443", "http_8001", "http_2784"],
    "mail":   ["smtp", "pop_3", "pop_2", "imap4", "nntp"],
    "remote": ["telnet", "ftp", "ftp_data", "login", "shell", "rlogin",
               "rsh", "exec", "ssh"],
    "infra":  ["domain", "domain_u", "ntp_u", "dns"],
    "other":  [],  # catch-all
}
GROUP_NAMES = list(SERVICE_GROUPS.keys())
_SVC2GROUP = {s: g for g, svcs in SERVICE_GROUPS.items() for s in svcs}


# ---------------------------------------------------------------- model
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
    cands = []
    if user_path:
        cands.append(user_path)
    cands += [
        os.path.join(os.getcwd(), "data"),
        os.path.join(HERE, "data"),
        os.path.join(HERE, "..", "data"),
        os.path.join(HERE, "..", "..", "network-ids-project", "data"),
    ]
    for c in cands:
        if all(os.path.exists(os.path.join(c, f)) for f in NEEDED):
            return os.path.abspath(c)
    raise SystemExit(
        "Could not find data files (%s).\n"
        "Put them in a 'data' folder next to this script or pass --data_dir.\n"
        "Looked in:\n%s" % (", ".join(NEEDED),
                            "\n".join("  - " + os.path.abspath(c) for c in cands)))


# ---------------------------------------------------------------- helpers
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
            model and step_fn(tf.convert_to_tensor(X[order[s:s + bs]], tf.float32), gvars, mu_t)
    return model.get_weights()


def aggregate(client_weights, agg_weights):
    w = np.asarray(agg_weights, float)
    w = w / w.sum()
    return [sum(cw[l] * wi for cw, wi in zip(client_weights, w))
            for l in range(len(client_weights[0]))]


def fedua_weights(client_losses, temp, eps=1e-6):
    """Paper Eq. 1: w_c = softmax( (1/(L_c+eps)) / T ).
    T defaults to the std of the scores (set in main) so the softmax is
    neither flat nor saturated; pass --temp to fix it explicitly."""
    s = 1.0 / (np.asarray(client_losses, float) + eps)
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
        "false_positive_rate": float(fp / (fp + tn)),
    }


def partition(X_normal, n_clients, mode, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_normal))
    if mode == "iid":
        parts = np.array_split(idx, n_clients)
    else:  # non-IID: unequal client sizes via a Dirichlet split
        props = rng.dirichlet(np.ones(n_clients) * 0.5)
        props = np.maximum(props, 0.03)
        props = props / props.sum()
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        parts = np.split(idx, cuts)
    return [X_normal[p] for p in parts], None


def partition_service(X_normal, services, n_clients, skew, seed):
    """Bank-vs-school split: each client gets a signature service group.
    `skew` in [0,1] = fraction of a group's rows sent to its signature client;
    the rest are spread evenly across all clients (so every client still has a
    realistic tail of mixed traffic). Returns (client_arrays, mix_table)."""
    rng = np.random.default_rng(seed)
    groups = np.array([_SVC2GROUP.get(s, "other") for s in services])

    # map each service group to a signature client (round-robin if counts differ)
    group_to_client = {g: i % n_clients for i, g in enumerate(GROUP_NAMES)}

    client_rows = [[] for _ in range(n_clients)]
    for g in GROUP_NAMES:
        rows = np.where(groups == g)[0]
        if len(rows) == 0:
            continue
        rng.shuffle(rows)
        n_sig = int(skew * len(rows))
        primary = group_to_client[g]
        client_rows[primary].extend(rows[:n_sig].tolist())
        for j, r in enumerate(rows[n_sig:]):      # spread the tail evenly
            client_rows[j % n_clients].append(int(r))

    client_arrays, mix = [], []
    for c in range(n_clients):
        rows = np.array(client_rows[c], dtype=int)
        rng.shuffle(rows)
        client_arrays.append(X_normal[rows])
        g_c = groups[rows]
        mix.append({g: round(float(np.mean(g_c == g)), 3) for g in GROUP_NAMES})
    return client_arrays, mix


# ---------------------------------------------------------------- one strategy
def run(name, cfg, client_data, X_test, y_test, input_dim, args):
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_autoencoder(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))

    client_sizes = [len(X) for X in client_data]
    # per-client validation split for the loss signal FedUA needs
    val = [X[: max(1, len(X) // 5)] for X in client_data]

    global_w = model.get_weights()
    history = []
    for rnd in range(1, args.rounds + 1):
        cw, losses = [], []
        for X, Xval in zip(client_data, val):
            w = local_train(model, step_fn, global_w, X, args.local_epochs,
                            args.batch_size, cfg.get("mu", 0.0), rng)
            cw.append(w)
            losses.append(float(np.mean(recon_error(model, Xval))))

        if cfg["agg"] == "size":
            aw = client_sizes
        elif cfg["agg"] == "fedua":
            temp = args.temp if args.temp else max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        global_w = aggregate(cw, aw)
        model.set_weights(global_w)

        m = score(model, client_data, X_test, y_test)
        m["round"] = rnd
        history.append(m)
        print(f"  [{name:>8}] round {rnd:>2}/{args.rounds} "
              f"acc {m['accuracy']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f}")
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--partition", choices=["iid", "non_iid", "service"],
                    default="non_iid")
    ap.add_argument("--skew", type=float, default=0.8,
                    help="service split: fraction of each service group sent to "
                         "its signature client (0-1, higher = more heterogeneous)")
    ap.add_argument("--temp", type=float, default=None,
                    help="FedUA softmax temperature (default: std of scores)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    print(f"Using data from: {data_dir}")
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    input_dim = X_normal.shape[1]

    if args.partition == "service":
        svc_path = os.path.join(data_dir, "service_train_normal.npy")
        if not os.path.exists(svc_path):
            raise SystemExit(
                "service_train_normal.npy not found — re-run the updated "
                "preprocess.py so it saves the service labels, then try again.")
        services = np.load(svc_path, allow_pickle=True)
        client_data, mix = partition_service(
            X_normal, services, args.clients, args.skew, args.seed)
    else:
        client_data, mix = partition(X_normal, args.clients, args.partition, args.seed)

    print(f"Partition: {args.partition} | client sizes: "
          f"{[len(X) for X in client_data]}")
    if mix is not None:
        sig = {GROUP_NAMES[i % len(GROUP_NAMES)]: i for i in range(args.clients)}
        inv = {i: g for g, i in sig.items()}
        print("Per-client traffic mix (fraction of each service group):")
        for c in range(args.clients):
            dom = max(mix[c], key=mix[c].get)
            print(f"  client {c} [signature: {inv.get(c, '-'):>6}] "
                  f"dominant={dom} ({mix[c][dom]:.0%}) | {mix[c]}")
    print()

    strategies = {
        "FedAvg":  {"agg": "size", "mu": 0.0},
        "FedProx": {"agg": "size", "mu": 0.01},
        "FedUA":   {"agg": "fedua", "mu": 0.0},   # the paper's method
    }

    results, timing = {}, {}
    for name, cfg in strategies.items():
        t0 = time.time()
        results[name] = run(name, cfg, client_data, X_test, y_test, input_dim, args)
        timing[name] = round(time.time() - t0, 1)
        print(f"  -> {name} done in {timing[name]}s\n")

    summary = {n: {"final": h[-1], "best_f1": max(x["f1"] for x in h),
                   "seconds": timing[n], "history": h} for n, h in results.items()}
    with open(os.path.join(OUT_DIR, "fedua_metrics.json"), "w") as f:
        json.dump({"config": vars(args), "summary": summary}, f, indent=2)

    # ---------- comparison graph ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"FedAvg": "#888780", "FedProx": "#D85A30", "FedUA": "#534AB7"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for name, h in results.items():
        r = [x["round"] for x in h]
        ax[0].plot(r, [x["f1"] for x in h], marker="o", ms=3, color=colors[name], label=name)
        ax[1].plot(r, [x["roc_auc"] for x in h], marker="o", ms=3, color=colors[name], label=name)
    ax[0].set(title="F1 per round", xlabel="Federated round", ylabel="F1 (KDDTest+)")
    ax[1].set(title="ROC-AUC per round", xlabel="Federated round", ylabel="ROC-AUC")
    for a in ax[:2]:
        a.grid(alpha=0.3); a.legend()

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics)); width = 0.25
    for i, name in enumerate(results):
        ax[2].bar(x + i * width, [results[name][-1][m] for m in metrics],
                  width, label=name, color=colors[name])
    ax[2].set(title="Final scores", xticks=x + width, ylim=(0, 1), ylabel="Score")
    ax[2].set_xticklabels(metrics, rotation=30, ha="right", fontsize=8)
    ax[2].legend(); ax[2].grid(alpha=0.3, axis="y")
    fig.suptitle(f"FedUA (paper method) vs FedAvg / FedProx  —  {args.partition} split",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fedua_comparison.png"), dpi=150)
    plt.close(fig)

    print("=" * 70)
    print(f"{'strategy':>9} | {'acc':>7} {'prec':>7} {'recall':>7} {'F1':>7} {'AUC':>7}")
    print("-" * 70)
    for n in results:
        fe = results[n][-1]
        print(f"{n:>9} | {fe['accuracy']:.4f}  {fe['precision']:.4f}  "
              f"{fe['recall']:.4f}  {fe['f1']:.4f}  {fe['roc_auc']:.4f}")
    print("=" * 70)
    print(f"\nSaved to {OUT_DIR}: fedua_metrics.json, fedua_comparison.png")


if __name__ == "__main__":
    main()
