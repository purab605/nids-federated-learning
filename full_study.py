"""
Unified study: 5 federated aggregation strategies across 4 experiments,
with charts AND an Excel export (metrics + embedded charts).

Strategies: FedAvg, FedProx, FedUA, FedAvgM, FedAdam
Experiments:
  - service      : bank-vs-school service split (5 clients, 25 rounds)
  - scalability  : vary number of clients (2,5,10,20,50)
  - compute      : unequal compute per client (local epochs 5,5,3,1,1)
  - rounds       : training length (15, 25, 50 rounds)
Metrics per run: accuracy, precision, recall, F1, ROC-AUC, training time (s)

Outputs (in output_full/):
  - one PNG chart per experiment (accuracy/F1/AUC + training time)
  - full_study.xlsx : one sheet per experiment + a Charts sheet with the images

    python full_study.py --data_dir ./data
    python full_study.py --data_dir ./data --quick          # fast wiring test
    python full_study.py --data_dir ./data --only service rounds
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_full")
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

# ---- the 5 strategies: weighting (how clients are weighted) + server rule ----
STRATEGIES = {
    "FedAvg":  dict(weighting="size",  mu=0.0, server="replace"),
    "FedProx": dict(weighting="size",  mu=0.01, server="replace"),
    "FedUA":   dict(weighting="fedua", mu=0.0, server="replace"),
    "FedAvgM": dict(weighting="size",  mu=0.0, server="momentum", beta=0.9, server_lr=0.5),
    "FedAdam": dict(weighting="size",  mu=0.0, server="adam",
                    server_lr=0.1, b1=0.9, b2=0.99, tau=1e-3),
}
COLORS = {"FedAvg": "#888780", "FedProx": "#D85A30", "FedUA": "#534AB7",
          "FedAvgM": "#1D9E75", "FedAdam": "#D4537E"}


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


def weighted_avg(client_weights, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(cw[l] * wi for cw, wi in zip(client_weights, w))
            for l in range(len(client_weights[0]))]


def fedua_weights(losses, temp, eps=1e-6):
    s = 1.0 / (np.asarray(losses, float) + eps)
    z = s / temp; z = z - z.max()
    e = np.exp(z); return e / e.sum()


def server_update(cfg, global_w, aggregated, state):
    if cfg["server"] == "replace":
        return aggregated
    delta = [a - g for a, g in zip(aggregated, global_w)]
    if cfg["server"] == "momentum":
        beta, lr = cfg["beta"], cfg.get("server_lr", 1.0)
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
        state["t"] += 1; t = state["t"]; new = []
        for i, d in enumerate(delta):
            state["m"][i] = b1 * state["m"][i] + (1 - b1) * d
            state["v"][i] = b2 * state["v"][i] + (1 - b2) * (d * d)
            mhat = state["m"][i] / (1 - b1 ** t)
            vhat = state["v"][i] / (1 - b2 ** t)
            new.append(global_w[i] + lr * mhat / (np.sqrt(vhat) + tau))
        return new
    raise ValueError(cfg["server"])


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


def run_strategy(name, cfg, client_data, X_test, y_test, input_dim, rounds,
                 epochs_per_client, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_autoencoder(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))
    sizes = [len(X) for X in client_data]
    val = [X[: max(1, len(X) // 5)] for X in client_data]
    global_w = model.get_weights()
    state = {}
    t0 = time.time()
    for _ in range(rounds):
        cw, losses = [], []
        for X, Xval, ep in zip(client_data, val, epochs_per_client):
            w = local_train(model, step_fn, global_w, X, ep, bs, cfg["mu"], rng)
            cw.append(w)
            losses.append(float(np.mean(recon_error(model, Xval))))
        if cfg["weighting"] == "size":
            aw = np.asarray(sizes, float); aw = aw / aw.sum()
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        aggregated = weighted_avg(cw, aw)
        global_w = server_update(cfg, global_w, aggregated, state)
        model.set_weights(global_w)
    dt = time.time() - t0
    m = score(model, client_data, X_test, y_test)
    m["time_s"] = dt
    return m


# ----------------------------- partitions -----------------------------
def partition_iid(X_normal, n_clients, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_normal))
    return [X_normal[p] for p in np.array_split(idx, n_clients)]


def partition_service(X_normal, services, n_clients, skew, seed):
    rng = np.random.default_rng(seed)
    groups = np.array([_SVC2GROUP.get(s, "other") for s in services])
    g2c = {g: i % n_clients for i, g in enumerate(GROUP_NAMES)}
    rows_per = [[] for _ in range(n_clients)]
    for g in GROUP_NAMES:
        rows = np.where(groups == g)[0]
        if len(rows) == 0:
            continue
        rng.shuffle(rows)
        n_sig = int(skew * len(rows))
        rows_per[g2c[g]].extend(rows[:n_sig].tolist())
        for j, r in enumerate(rows[n_sig:]):
            rows_per[j % n_clients].append(int(r))
    out = []
    for c in range(n_clients):
        rows = np.array(rows_per[c], dtype=int); rng.shuffle(rows)
        out.append(X_normal[rows])
    return out


# ----------------------------- experiments -----------------------------
def exp_service(data, args, S):
    X_normal, X_test, y_test, services, input_dim = data
    cd = partition_service(X_normal, services, 5, 0.8, args.seed)
    ep = [args.epochs] * 5
    rows = []
    for name, cfg in S.items():
        m = run_strategy(name, cfg, cd, X_test, y_test, input_dim,
                         args.rounds, ep, args.batch_size, args.seed)
        m["strategy"] = name
        rows.append(m)
        print(f"  [service] {name:>8} F1 {m['f1']:.4f} acc {m['accuracy']:.4f} "
              f"AUC {m['roc_auc']:.4f} {m['time_s']:.0f}s")
    return pd.DataFrame(rows).set_index("strategy")


def exp_compute(data, args, S):
    X_normal, X_test, y_test, services, input_dim = data
    cd = partition_service(X_normal, services, 5, 0.8, args.seed)
    tiers = args.compute_tiers
    rows = []
    for name, cfg in S.items():
        m = run_strategy(name, cfg, cd, X_test, y_test, input_dim,
                         args.rounds, tiers, args.batch_size, args.seed)
        m["strategy"] = name
        rows.append(m)
        print(f"  [compute] {name:>8} F1 {m['f1']:.4f} acc {m['accuracy']:.4f} "
              f"AUC {m['roc_auc']:.4f} {m['time_s']:.0f}s")
    return pd.DataFrame(rows).set_index("strategy")


def exp_scalability(data, args, S):
    X_normal, X_test, y_test, services, input_dim = data
    rows = []
    for nc in args.clients_list:
        cd = partition_iid(X_normal, nc, args.seed)
        ep = [args.epochs] * nc
        for name, cfg in S.items():
            m = run_strategy(name, cfg, cd, X_test, y_test, input_dim,
                             args.scal_rounds, ep, args.batch_size, args.seed)
            m["strategy"] = name; m["clients"] = nc
            rows.append(m)
            print(f"  [scal n={nc:>2}] {name:>8} F1 {m['f1']:.4f} "
                  f"AUC {m['roc_auc']:.4f} {m['time_s']:.0f}s")
    return pd.DataFrame(rows).set_index(["clients", "strategy"])


def exp_rounds(data, args, S):
    X_normal, X_test, y_test, services, input_dim = data
    cd = partition_service(X_normal, services, 5, 0.8, args.seed)
    rows = []
    for R in args.rounds_list:
        ep = [args.epochs] * 5
        for name, cfg in S.items():
            m = run_strategy(name, cfg, cd, X_test, y_test, input_dim,
                             R, ep, args.batch_size, args.seed)
            m["strategy"] = name; m["rounds"] = R
            rows.append(m)
            print(f"  [rounds R={R:>2}] {name:>8} F1 {m['f1']:.4f} "
                  f"AUC {m['roc_auc']:.4f} {m['time_s']:.0f}s")
    return pd.DataFrame(rows).set_index(["rounds", "strategy"])


# ----------------------------- charts -----------------------------
def chart_grouped(df, title, path, metrics=("accuracy", "f1", "roc_auc")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(df.index)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(metrics)); width = 0.8 / len(names)
    for i, nm in enumerate(names):
        vals = [df.loc[nm, m] for m in metrics]
        ax[0].bar(x + i * width, vals, width, label=nm, color=COLORS.get(nm))
    ax[0].set_xticks(x + 0.4 - width / 2); ax[0].set_xticklabels(metrics)
    ax[0].set_ylim(0, 1); ax[0].set_title(f"{title}: scores"); ax[0].grid(alpha=0.3, axis="y")
    ax[0].legend(fontsize=8)
    ax[1].bar(names, [df.loc[nm, "time_s"] for nm in names],
              color=[COLORS.get(n) for n in names])
    ax[1].set_ylabel("seconds"); ax[1].set_title(f"{title}: training time")
    ax[1].grid(alpha=0.3, axis="y")
    for lab in ax[1].get_xticklabels():
        lab.set_rotation(20)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def chart_vs(df, xcol, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = sorted(df.index.get_level_values(xcol).unique())
    names = list(dict.fromkeys(df.index.get_level_values("strategy")))
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for j, (metric, ttl) in enumerate([("f1", "F1"), ("roc_auc", "ROC-AUC"), ("time_s", "training time (s)")]):
        for nm in names:
            vals = [df.loc[(x, nm), metric] for x in xs]
            ax[j].plot(range(len(xs)), vals, marker="o", ms=5, color=COLORS.get(nm), label=nm)
        ax[j].set_xticks(range(len(xs))); ax[j].set_xticklabels([str(x) for x in xs])
        ax[j].set_xlabel(xcol); ax[j].set_title(f"{ttl} vs {xcol}"); ax[j].grid(alpha=0.3)
        ax[j].legend(fontsize=7)
    fig.suptitle(title, fontsize=13); fig.tight_layout()
    fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of: service compute scalability rounds")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    # full vs quick settings
    if args.quick:
        args.rounds, args.epochs = 3, 1
        args.scal_rounds = 2
        args.clients_list = [2, 5]
        args.rounds_list = [2, 3]
        args.compute_tiers = [2, 2, 1, 1, 1]
    else:
        args.rounds, args.epochs = 25, 3
        args.scal_rounds = 20
        args.clients_list = [2, 5, 10, 20, 50]
        args.rounds_list = [15, 25, 50]
        args.compute_tiers = [5, 5, 3, 1, 1]

    os.makedirs(OUT_DIR, exist_ok=True)
    data_dir = find_data_dir(args.data_dir)
    X_normal = np.load(os.path.join(data_dir, "X_train_normal.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    services = np.load(os.path.join(data_dir, "service_train_normal.npy"), allow_pickle=True)
    data = (X_normal, X_test, y_test, services, X_normal.shape[1])

    chosen = args.only or ["service", "compute", "scalability", "rounds"]
    print(f"Strategies: {', '.join(STRATEGIES)}")
    print(f"Experiments: {', '.join(chosen)}{'  (QUICK)' if args.quick else ''}\n")

    frames, charts = {}, []
    if "service" in chosen:
        print("== service split =="); df = exp_service(data, args, STRATEGIES)
        p = os.path.join(OUT_DIR, "chart_service.png"); chart_grouped(df, "Service split", p)
        frames["service"] = df; charts.append(p)
    if "compute" in chosen:
        print("== compute tiers =="); df = exp_compute(data, args, STRATEGIES)
        p = os.path.join(OUT_DIR, "chart_compute.png"); chart_grouped(df, "Compute heterogeneity", p)
        frames["compute"] = df; charts.append(p)
    if "scalability" in chosen:
        print("== scalability =="); df = exp_scalability(data, args, STRATEGIES)
        p = os.path.join(OUT_DIR, "chart_scalability.png"); chart_vs(df, "clients", "Scalability", p)
        frames["scalability"] = df; charts.append(p)
    if "rounds" in chosen:
        print("== rounds =="); df = exp_rounds(data, args, STRATEGIES)
        p = os.path.join(OUT_DIR, "chart_rounds.png"); chart_vs(df, "rounds", "Training length", p)
        frames["rounds"] = df; charts.append(p)

    # ---------- Excel: one sheet per experiment + a Charts sheet ----------
    xlsx = os.path.join(OUT_DIR, "full_study.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        for name, df in frames.items():
            df.round(4).to_excel(writer, sheet_name=name)
        from openpyxl.drawing.image import Image as XLImage
        ws = writer.book.create_sheet("Charts")
        row = 1
        for p in charts:
            ws.cell(row=row, column=1, value=os.path.basename(p))
            img = XLImage(p)
            img.width = int(img.width * 0.75); img.height = int(img.height * 0.75)
            ws.add_image(img, f"A{row + 1}")
            row += 32
    print(f"\nSaved to {OUT_DIR}:")
    print(f"  full_study.xlsx  (sheets: {', '.join(frames)} + Charts)")
    for p in charts:
        print(f"  {os.path.basename(p)}")


if __name__ == "__main__":
    main()
