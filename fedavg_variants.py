"""
The FedAvg family: five federated-averaging strategies on the NSL-KDD
autoencoder IDS, trained on the SAME data split and seed, then compared on
one graph.

All five share the same recipe (clients train the autoencoder locally on
their own normal traffic, only weights are shared, raw data never leaves a
client). They differ ONLY in two places:
  (a) the client's local objective, and
  (b) how the server combines the clients' updates each round.

Strategies
----------
1. FedAvg        - server averages client weights, weighted by each client's
                   number of records. The standard algorithm (McMahan 2017).
2. FedAvg-Equal  - same, but every client counts equally (plain mean),
                   regardless of how much data it has.
3. FedProx       - FedAvg aggregation, but each client adds a proximal term
                   (mu/2)||w - w_global||^2 to its local loss so it cannot
                   drift too far from the global model (Li et al. 2020).
4. FedAvgM       - the server keeps momentum over the average update
                   (Hsu et al. 2019): v = beta*v + delta; w = w + v.
5. FedAdam       - the server treats the average update as a gradient and
                   applies Adam to it (Reddi et al. 2021, "FedOpt").

Everything is plain TensorFlow (no Flower). SELF-CONTAINED: the model is
defined in this file and the data folder is found automatically (or passed
with --data_dir), so it does not need the original project layout.

It needs three preprocessed files (from src/preprocess.py):
    X_train_normal.npy, X_test.npy, y_test.npy
Put them in a `data` folder next to this script, or pass --data_dir.

    python fedavg_variants.py
    python fedavg_variants.py --data_dir "C:/path/to/network-ids-project/data"
    python fedavg_variants.py --clients 5 --rounds 15 --local_epochs 3
    python fedavg_variants.py --only FedAvg FedProx   # subset
"""

import argparse
import json
import os
import time

import numpy as np

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_variants")
NEEDED = ["X_train_normal.npy", "X_test.npy", "y_test.npy"]


def build_autoencoder(input_dim, encoding_dims=(64, 32, 16)):
    """Same architecture as Phase 1 (122->64->32->16->32->64->122)."""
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
    raise SystemExit(
        "Could not find the preprocessed data files.\n"
        f"Need {', '.join(NEEDED)} in one folder.\n"
        "Put them in a 'data' folder next to this script, or pass --data_dir, e.g.\n"
        '  python fedavg_variants.py --data_dir "C:/path/to/network-ids-project/data"\n'
        "(these .npy files come from running src/preprocess.py).\n\nLooked in:\n"
        + "\n".join(f"  - {os.path.abspath(c)}" for c in candidates)
    )

# Strategy settings. server: how the server combines updates.
# weighting: "size" = weight by #records, "equal" = plain mean.
# mu: proximal strength (0 = none). beta / adam_* : server-optimizer knobs.
STRATEGIES = {
    "FedAvg":       dict(server="replace",  weighting="size",  mu=0.0),
    "FedAvg-Equal": dict(server="replace",  weighting="equal", mu=0.0),
    "FedProx":      dict(server="replace",  weighting="size",  mu=0.01),
    "FedAvgM":      dict(server="momentum", weighting="size",  mu=0.0,
                         beta=0.9, server_lr=0.5),
    "FedAdam":      dict(server="adam",     weighting="size",  mu=0.0,
                         server_lr=0.1, b1=0.9, b2=0.99, tau=1e-3),
}


def reconstruction_error(model, X):
    recon = model.predict(X, batch_size=4096, verbose=0)
    return np.mean(np.square(X - recon), axis=1)


def make_train_step(model, optimizer):
    """A compiled local training step with an optional proximal term.
    mu and the global weights are passed in as tensors so changing them
    across rounds does not force a re-trace."""
    @tf.function
    def step(x, global_vars, mu):
        with tf.GradientTape() as tape:
            recon = model(x, training=True)
            loss = tf.reduce_mean(tf.square(x - recon))
            if len(global_vars) > 0:
                prox = tf.add_n([
                    tf.reduce_sum(tf.square(w - gw))
                    for w, gw in zip(model.trainable_variables, global_vars)
                ])
                loss = loss + (mu / 2.0) * prox
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def local_train(model, step_fn, global_weights, X, epochs, batch_size, mu, rng):
    """Train `model` locally starting from global_weights. Returns the new
    weights (as numpy arrays)."""
    model.set_weights(global_weights)
    global_vars = [tf.constant(w) for w in model.get_weights()] if mu > 0 else []
    mu_t = tf.constant(mu, dtype=tf.float32)
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            batch = X[order[s:s + batch_size]]
            step_fn(tf.convert_to_tensor(batch, dtype=tf.float32), global_vars, mu_t)
    return model.get_weights()


def weighted_average(client_weights, weights):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return [
        sum(cw[layer] * wi for cw, wi in zip(client_weights, w))
        for layer in range(len(client_weights[0]))
    ]


def server_update(cfg, global_w, aggregated, state):
    """Combine the aggregated client weights into a new global model,
    according to the strategy's server rule."""
    delta = [a - g for a, g in zip(aggregated, global_w)]  # average update

    if cfg["server"] == "replace":
        return aggregated

    if cfg["server"] == "momentum":
        beta = cfg["beta"]
        lr = cfg.get("server_lr", 1.0)
        if state.get("v") is None:
            state["v"] = [np.zeros_like(d) for d in delta]
        state["v"] = [beta * v + d for v, d in zip(state["v"], delta)]
        return [g + lr * v for g, v in zip(global_w, state["v"])]

    if cfg["server"] == "adam":
        b1, b2, tau, lr = cfg["b1"], cfg["b2"], cfg["tau"], cfg["server_lr"]
        if state.get("m") is None:
            state["m"] = [np.zeros_like(d) for d in delta]
            state["v"] = [np.zeros_like(d) for d in delta]
            state["t"] = 0
        state["t"] += 1
        t = state["t"]
        new = []
        for i, d in enumerate(delta):
            state["m"][i] = b1 * state["m"][i] + (1 - b1) * d
            state["v"][i] = b2 * state["v"][i] + (1 - b2) * (d * d)
            mhat = state["m"][i] / (1 - b1 ** t)
            vhat = state["v"][i] / (1 - b2 ** t)
            new.append(global_w[i] + lr * mhat / (np.sqrt(vhat) + tau))
        return new

    raise ValueError(cfg["server"])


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
    }


def run_strategy(name, cfg, client_data, client_sizes, X_test, y_test,
                 input_dim, args):
    rng = np.random.default_rng(args.seed)
    tf.keras.utils.set_random_seed(args.seed)  # same init weights for every strategy

    model = build_autoencoder(input_dim)
    optimizer = tf.keras.optimizers.Adam(1e-3)
    step_fn = make_train_step(model, optimizer)

    global_w = model.get_weights()
    agg_weights = client_sizes if cfg["weighting"] == "size" else [1] * len(client_data)
    state = {}
    history = []

    for rnd in range(1, args.rounds + 1):
        client_weights = [
            local_train(model, step_fn, global_w, X, args.local_epochs,
                        args.batch_size, cfg["mu"], rng)
            for X in client_data
        ]
        aggregated = weighted_average(client_weights, agg_weights)
        global_w = server_update(cfg, global_w, aggregated, state)
        model.set_weights(global_w)

        m = score(model, client_data, X_test, y_test)
        m["round"] = rnd
        history.append(m)
        print(f"  [{name:>12}] round {rnd:>2}/{args.rounds} "
              f"acc {m['accuracy']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f}")
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None,
                    help="folder with X_train_normal.npy, X_test.npy, y_test.npy")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of strategy names to run")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    print(f"Using data from: {data_dir}")
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    input_dim = X_normal.shape[1]

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(X_normal))
    client_data = [X_normal[p] for p in np.array_split(idx, args.clients)]
    client_sizes = [len(X) for X in client_data]

    chosen = args.only or list(STRATEGIES.keys())
    for n in chosen:
        if n not in STRATEGIES:
            raise SystemExit(f"Unknown strategy '{n}'. Choices: {list(STRATEGIES)}")

    n_params = int(build_autoencoder(input_dim).count_params())
    print(f"{args.clients} clients | {args.rounds} rounds | {args.local_epochs} local epochs "
          f"| model params {n_params:,}")
    print(f"Strategies: {', '.join(chosen)}\n")

    results, timing = {}, {}
    for name in chosen:
        t0 = time.time()
        results[name] = run_strategy(name, STRATEGIES[name], client_data,
                                     client_sizes, X_test, y_test, input_dim, args)
        timing[name] = round(time.time() - t0, 1)
        print(f"  -> {name} done in {timing[name]}s\n")

    # ---- save raw results ----
    summary = {
        name: {
            "final": hist[-1],
            "best_f1_round": max(hist, key=lambda h: h["f1"])["round"],
            "best_f1": max(h["f1"] for h in hist),
            "seconds": timing[name],
            "history": hist,
        }
        for name, hist in results.items()
    }
    with open(os.path.join(OUT_DIR, "variants_metrics.json"), "w") as f:
        json.dump({"config": vars(args), "parameters": n_params,
                   "summary": summary}, f, indent=2)

    # ---- comparison graph ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = plt.cm.tab10(np.linspace(0, 1, len(chosen)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for (name, hist), c in zip(results.items(), colors):
        r = [h["round"] for h in hist]
        axes[0].plot(r, [h["f1"] for h in hist], marker="o", ms=3, color=c, label=name)
        axes[1].plot(r, [h["roc_auc"] for h in hist], marker="o", ms=3, color=c, label=name)
    axes[0].set(title="F1 per round", xlabel="Federated round", ylabel="F1 (KDDTest+)")
    axes[1].set(title="ROC-AUC per round", xlabel="Federated round", ylabel="ROC-AUC")
    for ax in axes[:2]:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # final-score grouped bars
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics))
    width = 0.8 / len(chosen)
    for i, (name, c) in enumerate(zip(chosen, colors)):
        vals = [results[name][-1][m] for m in metrics]
        axes[2].bar(x + i * width, vals, width, label=name, color=c)
    axes[2].set(title="Final scores", xticks=x + 0.4 - width / 2,
                ylabel="Score", ylim=(0, 1))
    axes[2].set_xticklabels(metrics, rotation=30, ha="right", fontsize=8)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")

    fig.suptitle("FedAvg family on NSL-KDD autoencoder IDS", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fedavg_variants_comparison.png"), dpi=150)
    plt.close(fig)

    # ---- final table ----
    print("=" * 78)
    print(f"{'strategy':>13} | {'acc':>7} {'prec':>7} {'recall':>7} {'F1':>7} "
          f"{'AUC':>7} {'FPR':>7} | {'best F1':>7}")
    print("-" * 78)
    for name in chosen:
        fe = results[name][-1]
        print(f"{name:>13} | {fe['accuracy']:.4f}  {fe['precision']:.4f}  "
              f"{fe['recall']:.4f}  {fe['f1']:.4f}  {fe['roc_auc']:.4f}  "
              f"{fe['false_positive_rate']:.4f} | {summary[name]['best_f1']:.4f}")
    print("=" * 78)
    print(f"\nSaved to {os.path.abspath(OUT_DIR)}: "
          f"variants_metrics.json, fedavg_variants_comparison.png")


if __name__ == "__main__":
    main()
