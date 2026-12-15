"""
ANN version of the unified study: a SUPERVISED ANN / MLP (fully-connected
feed-forward network) classifier in the same federated framework as the
autoencoder study.

Same 5 aggregation strategies (FedAvg, FedProx, FedUA, FedAvgM, FedAdam) and
same 4 experiments (service, compute, scalability, rounds), so the results
line up one-for-one with full_study.py (the autoencoder).

KEY DIFFERENCES vs the autoencoder:
  - Supervised: trains on the FULL labelled set (normal + attack), not normal-only.
  - Loss = binary cross-entropy; model outputs P(attack).
  - Scoring is direct: pred = (P(attack) > 0.5); AUC from the probability.
    (No reconstruction-error threshold — that was autoencoder-specific.)

Outputs (in output_ann/):
  - one PNG chart per experiment (accuracy/F1/AUC + training time)
  - full_study_ann.xlsx : one sheet per experiment + a Charts sheet with images
  - one {experiment}.csv per experiment (saved as soon as it finishes)

    python full_study_ann.py --data_dir ./data
    python full_study_ann.py --data_dir ./data --quick
    python full_study_ann.py --data_dir ./data --only service rounds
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
    roc_auc_score,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_ann")
# supervised -> needs the FULL labelled training set. service_train_all.npy is
# auto-derived from KDDTrain+.txt if it is not already present (see ensure_service_all).
NEEDED = ["X_train_all.npy", "y_train.npy", "X_test.npy", "y_test.npy"]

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


def build_ann(input_dim):
    """ANN = fully-connected feed-forward network (multilayer perceptron) binary
    classifier: 122 -> 128 -> 64 -> 32 -> 1, ReLU hidden units, dropout for
    regularization, sigmoid output = P(attack)."""
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inputs, out, name="ids_ann")
    return m


def find_data_dir(user_path):
    cands = [user_path] if user_path else []
    cands += [os.path.join(os.getcwd(), "data"), os.path.join(HERE, "data")]
    for c in cands:
        if c and all(os.path.exists(os.path.join(c, f)) for f in NEEDED):
            return os.path.abspath(c)
    raise SystemExit(
        "Could not find data files (%s) in %s.\n"
        "Run preprocess.py first (it creates them), then pass --data_dir."
        % (", ".join(NEEDED), cands))


def ensure_service_all(data_dir, n_expected):
    """service_train_all.npy = the 'service' of EVERY training row (not just normal).
    If it is missing, derive it from KDDTrain+.txt (column index 2) so the script
    is self-contained and runs anywhere the standard data folder exists."""
    path = os.path.join(data_dir, "service_train_all.npy")
    if os.path.exists(path):
        svc = np.load(path, allow_pickle=True)
        if len(svc) == n_expected:
            return svc
        print("  (service_train_all.npy row count mismatch — rebuilding)")
    raw = os.path.join(data_dir, "KDDTrain+.txt")
    if not os.path.exists(raw):
        raise SystemExit(
            "service_train_all.npy is missing and KDDTrain+.txt is not in %s, so the "
            "service split cannot be built. Put KDDTrain+.txt in the data folder." % data_dir)
    svc = np.array([line.split(",")[2] for line in open(raw) if line.strip()], dtype=object)
    if len(svc) != n_expected:
        raise SystemExit("KDDTrain+.txt has %d rows but X_train_all has %d — they must match."
                         % (len(svc), n_expected))
    np.save(path, svc)
    print(f"  (derived service_train_all.npy with {len(svc):,} rows)")
    return svc


_BCE = keras.losses.BinaryCrossentropy()


def make_train_step(model, opt):
    @tf.function
    def step(x, y, global_vars, mu):
        with tf.GradientTape() as tape:
            pred = model(x, training=True)
            loss = _BCE(y, pred)
            if len(global_vars) > 0:
                prox = tf.add_n([tf.reduce_sum(tf.square(w - gw))
                                 for w, gw in zip(model.trainable_variables, global_vars)])
                loss = loss + (mu / 2.0) * prox
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def val_loss(model, X, y):
    p = model.predict(X, batch_size=4096, verbose=0).ravel()
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def local_train(model, step_fn, global_weights, X, y, epochs, bs, mu, rng):
    model.set_weights(global_weights)
    gvars = [tf.constant(w) for w in model.get_weights()] if mu > 0 else []
    mu_t = tf.constant(mu, dtype=tf.float32)
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            step_fn(tf.convert_to_tensor(X[idx], tf.float32),
                    tf.convert_to_tensor(y[idx].reshape(-1, 1), tf.float32),
                    gvars, mu_t)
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


def score(model, X_test, y_test):
    prob = model.predict(X_test, batch_size=4096, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }


def run_strategy(name, cfg, client_data, X_test, y_test, input_dim, rounds,
                 epochs_per_client, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_ann(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))
    sizes = [len(X) for X, _ in client_data]
    val = [(X[: max(1, len(X) // 5)], y[: max(1, len(y) // 5)]) for X, y in client_data]
    global_w = model.get_weights()
    state = {}
    t0 = time.time()
    for _ in range(rounds):
        cw, losses = [], []
        for (X, y), (Xval, yval), ep in zip(client_data, val, epochs_per_client):
            w = local_train(model, step_fn, global_w, X, y, ep, bs, cfg["mu"], rng)
            cw.append(w)
            losses.append(val_loss(model, Xval, yval))
        if cfg["weighting"] == "size":
            aw = np.asarray(sizes, float); aw = aw / aw.sum()
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        aggregated = weighted_avg(cw, aw)
        global_w = server_update(cfg, global_w, aggregated, state)
        model.set_weights(global_w)
    dt = time.time() - t0
    m = score(model, X_test, y_test)
    m["time_s"] = dt
    return m


# ----------------------------- partitions (carry labels) -----------------------------
def partition_iid(X, y, n_clients, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return [(X[p], y[p]) for p in np.array_split(idx, n_clients)]


def partition_service(X, y, services, n_clients, skew, seed):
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
        out.append((X[rows], y[rows]))
    return out


# ----------------------------- experiments -----------------------------
def exp_service(data, args, S):
    X, y, X_test, y_test, services, input_dim = data
    cd = partition_service(X, y, services, 5, 0.8, args.seed)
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
    X, y, X_test, y_test, services, input_dim = data
    cd = partition_service(X, y, services, 5, 0.8, args.seed)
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
    X, y, X_test, y_test, services, input_dim = data
    rows = []
    for nc in args.clients_list:
        cd = partition_iid(X, y, nc, args.seed)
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
    X, y, X_test, y_test, services, input_dim = data
    cd = partition_service(X, y, services, 5, 0.8, args.seed)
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of: service compute scalability rounds")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=256)
    # optional overrides (take precedence over the defaults below)
    ap.add_argument("--rounds_ovr", type=int, default=None)
    ap.add_argument("--scal_rounds_ovr", type=int, default=None)
    ap.add_argument("--rounds_list_ovr", type=int, nargs="+", default=None)
    ap.add_argument("--compute_tiers_ovr", type=int, nargs="+", default=None)
    args = ap.parse_args()

    # Settings. The ANN is SUPERVISED and converges in far fewer updates than the
    # autoencoder (it reaches its plateau in a handful of rounds), so matching the
    # autoencoder's 25-round / 3-local-epoch budget would only burn time
    # re-confirming converged numbers. We therefore use 1 local epoch per round and
    # a 15-round base, but keep the SAME 5 strategies, the SAME 4 experiments, and
    # the SAME 15/25/50 range for the training-length experiment, so the comparison
    # against the autoencoder study is one-for-one on everything that matters.
    if args.quick:
        args.rounds, args.epochs = 3, 1
        args.scal_rounds = 2
        args.clients_list = [2, 5]
        args.rounds_list = [2, 3]
        args.compute_tiers = [2, 2, 1, 1, 1]
    else:
        args.rounds, args.epochs = 15, 1
        args.scal_rounds = 10
        args.clients_list = [2, 5, 10, 20, 50]
        args.rounds_list = [15, 25, 50]
        args.compute_tiers = [4, 4, 2, 1, 1]

    # apply any overrides
    if args.rounds_ovr is not None:
        args.rounds = args.rounds_ovr
    if args.scal_rounds_ovr is not None:
        args.scal_rounds = args.scal_rounds_ovr
    if args.rounds_list_ovr is not None:
        args.rounds_list = args.rounds_list_ovr
    if args.compute_tiers_ovr is not None:
        args.compute_tiers = args.compute_tiers_ovr

    os.makedirs(OUT_DIR, exist_ok=True)
    data_dir = find_data_dir(args.data_dir)
    X = np.load(os.path.join(data_dir, "X_train_all.npy"))
    y = np.load(os.path.join(data_dir, "y_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    services = ensure_service_all(data_dir, len(X))
    data = (X, y, X_test, y_test, services, X.shape[1])

    chosen = args.only or ["service", "compute", "scalability", "rounds"]
    print("MODEL: supervised ANN / MLP classifier (binary cross-entropy)")
    print(f"Train rows: {len(X):,} (attack ratio {y.mean():.3f}) | Test rows: {len(X_test):,}")
    print(f"Strategies: {', '.join(STRATEGIES)}")
    print(f"Experiments: {', '.join(chosen)}{'  (QUICK)' if args.quick else ''}\n")

    EXPERIMENTS = {
        "service": (exp_service, lambda df, p: chart_grouped(df, "ANN — Service split", p), "chart_service.png"),
        "compute": (exp_compute, lambda df, p: chart_grouped(df, "ANN — Compute heterogeneity", p), "chart_compute.png"),
        "scalability": (exp_scalability, lambda df, p: chart_vs(df, "clients", "ANN — Scalability", p), "chart_scalability.png"),
        "rounds": (exp_rounds, lambda df, p: chart_vs(df, "rounds", "ANN — Training length", p), "chart_rounds.png"),
    }
    frames, charts = {}, []
    for name in chosen:
        fn, chartfn, png = EXPERIMENTS[name]
        print(f"== {name} ==")
        df = fn(data, args, STRATEGIES)
        frames[name] = df
        os.makedirs(OUT_DIR, exist_ok=True)
        try:
            df.round(4).to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
            print(f"  (saved {name}.csv)")
        except Exception as e:
            print(f"  (warning: could not save {name}.csv: {e})")
        p = os.path.join(OUT_DIR, png)
        try:
            chartfn(df, p); charts.append(p)
        except Exception as e:
            print(f"  (warning: chart for {name} failed: {e} — CSV results are still saved)")

    # ---------- Excel: one sheet per experiment + a Charts sheet ----------
    os.makedirs(OUT_DIR, exist_ok=True)
    xlsx = os.path.join(OUT_DIR, "full_study_ann.xlsx")
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
            for name, df in frames.items():
                df.round(4).to_excel(writer, sheet_name=name)
            from openpyxl.drawing.image import Image as XLImage
            ws = writer.book.create_sheet("Charts")
            row = 1
            for p in charts:
                if not os.path.exists(p):
                    continue
                ws.cell(row=row, column=1, value=os.path.basename(p))
                img = XLImage(p)
                img.width = int(img.width * 0.75); img.height = int(img.height * 0.75)
                ws.add_image(img, f"A{row + 1}")
                row += 32
        print(f"\nSaved {xlsx}  (sheets: {', '.join(frames)} + Charts)")
    except Exception as e:
        print(f"\n(warning: Excel save failed: {e} — per-experiment CSVs are in {OUT_DIR})")
    print(f"Outputs in {OUT_DIR}: " + ", ".join([f"{n}.csv" for n in frames]
          + [os.path.basename(p) for p in charts]))


if __name__ == "__main__":
    main()
