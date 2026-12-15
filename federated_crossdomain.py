"""
Cross-domain FEDERATED IDS: each dataset is one organization (client).
=====================================================================

Idea (what you asked for): train ONE global autoencoder across ALL datasets at
once -- NSL-KDD + the new ones (medical / bank / school / defence / IoT) -- with
each dataset acting as a federated client, then TEST the global model on each
dataset separately.

Because the datasets have different columns, the model is built on the handful of
flow features they all share. Since NSL-KDD is included, the common schema is what
KDD also has:
      duration , source bytes , destination bytes , protocol
The script auto-detects these columns in every file (they're named differently in
each dataset) and prints exactly what it mapped, so you can see it did the right
thing. Any dataset missing one of them is reported.

Strategies compared: FedAvg, FedUA, FedAvgM.

--------------------------------------------------------------------------
HOW TO RUN
--------------------------------------------------------------------------
1) Edit the DATASETS list below: point each entry at your file(s) and give its
   label column + which value means "normal". Delete entries you don't have.
2) Install deps once:
      python -m pip install numpy pandas scikit-learn tensorflow matplotlib openpyxl
3) Run:
      python federated_crossdomain.py
      python federated_crossdomain.py --rounds 25
      python federated_crossdomain.py --quick          # fast check it works

Output (in output_crossdomain/): per-dataset results CSV, a chart, and an Excel file.
--------------------------------------------------------------------------
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve,
)


def best_f1_threshold(y, p):
    """Pick the probability cutoff that maximizes F1 on (y, p). Leakage-free when
    y,p come from TRAINING data; the chosen cutoff is then applied to the test set."""
    if len(np.unique(y)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    if len(thr) == 0:
        return 0.5
    i = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thr[min(i, len(thr) - 1)])

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_crossdomain")

# =========================================================================
# EDIT THIS: one entry per dataset = one federated client.
#   - single file:        csv="file.csv"          (script makes its own split)
#   - separate train/test: train="tr.csv", test="te.csv"
#   - KDD text files:      kdd=True (no header; standard NSL-KDD columns applied)
#   - label_col: name of the label column (ignored for kdd=True -> 'label')
#   - normal_label: the value that means normal/benign traffic
# Delete any entry you don't have the data for.
# =========================================================================
DATASETS = [
    dict(name="kdd",     kdd=True,  train="data/KDDTrain+.txt", test="data/KDDTest+.txt",
         normal_label="normal"),
    dict(name="defence", train="UNSW_NB15_training-set.csv", test="UNSW_NB15_testing-set.csv",
         label_col="label", normal_label="0"),
    dict(name="school",  csv="cicids2017_all.csv", label_col="Label", normal_label="BENIGN"),
    dict(name="medical", csv="wustl-ehms-2020_with_attacks_categories.csv",
         label_col="Label", normal_label="0"),
    dict(name="iot",     csv="train_test_network.csv", label_col="label", normal_label="0"),
]

# the shared schema (what NSL-KDD also has). Column-name aliases, lowercased.
ALIASES = {
    "duration":  ["duration", "dur", "flow duration", "flow_duration"],
    "src_bytes": ["src_bytes", "sbytes", "srcbytes", "total length of fwd packets",
                  "totlen fwd pkts", "src_bytes_sum", "orig_bytes", "flow_bytes_s"],
    "dst_bytes": ["dst_bytes", "dbytes", "dstbytes", "total length of bwd packets",
                  "totlen bwd pkts", "resp_bytes"],
}
PROTO_ALIASES = ["protocol_type", "proto", "protocol"]
PROTO_CATS = ["tcp", "udp", "icmp", "other"]

KDD_COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

STRATEGIES = {
    "FedAvg":  dict(weighting="size",  server="replace"),
    "FedUA":   dict(weighting="fedua", server="replace"),
    "FedAvgM": dict(weighting="size",  server="momentum", beta=0.9, server_lr=0.5),
}
COLORS = {"FedAvg": "#888780", "FedUA": "#534AB7", "FedAvgM": "#1D9E75"}


# ============================ model + federated core ============================
def build_autoencoder(input_dim, encoding_dims=None):
    # bottleneck MUST be smaller than input_dim or the AE just copies its input
    # (useless for anomaly detection). Scale the layers to the feature count.
    if encoding_dims is None:
        if input_dim <= 10:
            encoding_dims = (max(4, input_dim), max(2, input_dim // 2))
        else:
            encoding_dims = (32, 16, 8)
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for d in encoding_dims:
        x = layers.Dense(d, activation="relu")(x)
        x = layers.Dropout(0.1)(x)
    for d in reversed(encoding_dims[:-1]):
        x = layers.Dense(d, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)
    m = keras.Model(inputs, out, name="xdomain_ae")
    m.compile(optimizer="adam", loss="mse")
    return m


def recon_error(model, X):
    r = model.predict(X, batch_size=4096, verbose=0)
    return np.mean(np.square(X - r), axis=1)


def make_train_step(model, opt):
    @tf.function
    def step(x):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(x - model(x, training=True)))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def local_train(model, step_fn, gw, X, epochs, bs, rng):
    model.set_weights(gw)
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            step_fn(tf.convert_to_tensor(X[order[s:s + bs]], tf.float32))
    return model.get_weights()


def weighted_avg(cw, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(c[l] * wi for c, wi in zip(cw, w)) for l in range(len(cw[0]))]


def fedua_weights(losses, temp, eps=1e-6):
    s = 1.0 / (np.asarray(losses, float) + eps)
    z = s / temp; z = z - z.max()
    e = np.exp(z); return e / e.sum()


def server_update(cfg, gw, agg, state):
    if cfg["server"] == "replace":
        return agg
    beta, lr = cfg["beta"], cfg.get("server_lr", 1.0)
    delta = [a - g for a, g in zip(agg, gw)]
    if state.get("v") is None:
        state["v"] = [np.zeros_like(d) for d in delta]
    # normalized momentum: v = beta*v + (1-beta)*delta  -> steady-state step ~ lr*delta
    # (plain beta*v+delta blows up to ~lr/(1-beta)*delta and diverges on this classifier)
    state["v"] = [beta * v + (1 - beta) * d for v, d in zip(state["v"], delta)]
    return [g + lr * v for g, v in zip(gw, state["v"])]


def train_federated(cfg, client_train, input_dim, rounds, epochs, bs, seed):
    """client_train: list of normal-only feature arrays, one per dataset/client."""
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_autoencoder(input_dim)
    step_fn = make_train_step(model, keras.optimizers.Adam(1e-3))
    sizes = [len(X) for X in client_train]
    val = [X[: max(1, len(X) // 5)] for X in client_train]
    gw = model.get_weights()
    state = {}
    for _ in range(rounds):
        cw, losses = [], []
        for X, Xval in zip(client_train, val):
            cw.append(local_train(model, step_fn, gw, X, epochs, bs, rng))
            losses.append(float(np.mean(recon_error(model, Xval))))
        if cfg["weighting"] == "size":
            aw = np.asarray(sizes, float); aw = aw / aw.sum()
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        gw = server_update(cfg, gw, weighted_avg(cw, aw), state)
        model.set_weights(gw)
    return model


def evaluate(model, X_train_normal, X_test, y_test):
    thr = float(np.percentile(recon_error(model, X_train_normal), 95))
    err = recon_error(model, X_test)
    pred = (err > thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, err)) if len(np.unique(y_test)) > 1 else float("nan"),
        "threshold": round(thr, 4),
    }


# -------- supervised classifier (ANN) path: directly learns attack vs normal --------
_BCE = keras.losses.BinaryCrossentropy()


def build_classifier(input_dim):
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="xdomain_ann")


def make_sup_step(model, opt):
    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = _BCE(y, model(x, training=True))
        g = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss
    return step


def local_train_sup(model, step_fn, gw, X, y, epochs, bs, rng):
    model.set_weights(gw); n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            step_fn(tf.convert_to_tensor(X[idx], tf.float32),
                    tf.convert_to_tensor(y[idx].reshape(-1, 1), tf.float32))
    return model.get_weights()


def train_federated_sup(cfg, client_X, client_y, input_dim, rounds, epochs, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_classifier(input_dim)
    step_fn = make_sup_step(model, keras.optimizers.Adam(1e-3))
    sizes = [len(X) for X in client_X]
    val = [(X[: max(1, len(X) // 5)], y[: max(1, len(y) // 5)])
           for X, y in zip(client_X, client_y)]
    gw = model.get_weights(); state = {}
    for _ in range(rounds):
        cw, losses = [], []
        for X, y, (Xv, yv) in zip(client_X, client_y, val):
            cw.append(local_train_sup(model, step_fn, gw, X, y, epochs, bs, rng))
            p = np.clip(model.predict(Xv, batch_size=4096, verbose=0).ravel(), 1e-7, 1 - 1e-7)
            losses.append(float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))))
        if cfg["weighting"] == "size":
            aw = np.asarray(sizes, float); aw = aw / aw.sum()
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        gw = server_update(cfg, gw, weighted_avg(cw, aw), state)
        model.set_weights(gw)
    return model


def evaluate_sup(model, X_train, y_train, X_test, y_test):
    # calibrate the cutoff on TRAINING data (max-F1), then apply it to the test set,
    # so a global model whose probabilities aren't centered on 0.5 still scores properly.
    p_tr = model.predict(X_train, batch_size=4096, verbose=0).ravel()
    thr = best_f1_threshold(y_train, p_tr)
    p = model.predict(X_test, batch_size=4096, verbose=0).ravel()
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, p)) if len(np.unique(y_test)) > 1 else float("nan"),
        "threshold": round(thr, 4),
    }


# ============================ loading + common-feature extraction ============================
def read_any(path):
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if low.endswith((".txt",)):
        return pd.read_csv(path, header=None, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _match(colmap_lc, aliases):
    for a in aliases:
        if a in colmap_lc:
            return colmap_lc[a]
    return None


def map_proto(v):
    s = str(v).strip().lower()
    if s in ("6", "6.0", "tcp"):  return "tcp"
    if s in ("17", "17.0", "udp"): return "udp"
    if s in ("1", "1.0", "icmp"):  return "icmp"
    return "other"


def extract_common(df, label_col, normal_label, name):
    """Return (common_df with columns [duration,src_bytes,dst_bytes(,proto)], y, found_numeric, has_proto)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    colmap_lc = {c.lower(): c for c in df.columns}

    if label_col not in df.columns:
        # try case-insensitive
        if label_col.lower() in colmap_lc:
            label_col = colmap_lc[label_col.lower()]
        else:
            raise SystemExit(f"[{name}] label column '{label_col}' not found. Columns:\n{list(df.columns)}")

    y = (df[label_col].astype(str).str.strip().str.lower()
         != str(normal_label).strip().lower()).astype(int).values

    out = {}
    found = []
    for feat, aliases in ALIASES.items():
        col = _match(colmap_lc, aliases)
        if col is not None:
            v = pd.to_numeric(df[col], errors="coerce")
            out[feat] = v
            found.append(feat)
    proto_col = _match(colmap_lc, PROTO_ALIASES)
    has_proto = proto_col is not None
    if has_proto:
        out["proto"] = df[proto_col].map(map_proto)

    common = pd.DataFrame(out)
    mapped = ", ".join(f"{f}<-'{_match(colmap_lc, ALIASES[f]) if f in ALIASES else proto_col}'"
                       for f in (found + (["proto"] if has_proto else [])))
    print(f"  [{name}] mapped: {mapped or '(none!)'}"
          + ("" if len(found) == 3 else f"  <-- MISSING numeric: {set(ALIASES)-set(found)}"))
    return common, y, set(found), has_proto


def load_dataset(spec):
    """Return (train_df, test_df, label_col, normal_label)."""
    name = spec["name"]
    label_col = spec.get("label_col", "label")
    normal = spec.get("normal_label", "normal")
    if spec.get("kdd"):
        tr = pd.read_csv(spec["train"], header=None, low_memory=False)
        te = pd.read_csv(spec["test"], header=None, low_memory=False)
        for d in (tr, te):
            d.columns = KDD_COLS[: d.shape[1]]
        # KDD label column holds attack names; normalize 'normal' vs attack
        return tr, te, "label", "normal"
    if spec.get("train") and spec.get("test"):
        return read_any(spec["train"]), read_any(spec["test"]), label_col, normal
    df = read_any(spec["csv"])
    df.columns = [str(c).strip() for c in df.columns]
    # split: 60% of NORMAL rows -> train ; rest + all attacks -> test
    lc = {c.lower(): c for c in df.columns}
    lcol = label_col if label_col in df.columns else lc.get(label_col.lower(), label_col)
    rng = np.random.default_rng(42)
    is_norm = (df[lcol].astype(str).str.strip().str.lower() == str(normal).strip().lower()).values
    nidx = np.where(is_norm)[0]; rng.shuffle(nidx)
    cut = int(0.6 * len(nidx))
    tr = df.iloc[nidx[:cut]].copy()
    te = df.iloc[np.concatenate([nidx[cut:], np.where(~is_norm)[0]])].copy()
    return tr, te, lcol, normal


# ============================ main ============================
def build_features(common_df, numeric_cols, has_proto_global):
    """common_df -> float matrix using the GLOBAL shared columns (numeric + proto one-hot)."""
    parts = [common_df[c].to_numpy(dtype="float64").reshape(-1, 1) for c in numeric_cols]
    X = np.hstack(parts) if parts else np.zeros((len(common_df), 0))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if has_proto_global:
        proto = common_df["proto"] if "proto" in common_df.columns else pd.Series(["other"] * len(common_df))
        oh = np.zeros((len(common_df), len(PROTO_CATS)))
        for i, cat in enumerate(PROTO_CATS):
            oh[:, i] = (proto.values == cat).astype(float)
        X = np.hstack([X, oh])
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--model", choices=["ann", "autoencoder"], default="ann",
                    help="ann = supervised classifier (better F1); autoencoder = unsupervised")
    args = ap.parse_args()
    if args.quick:
        args.rounds, args.local_epochs = 3, 1
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- load every dataset, extract its common features ----
    clients = []   # dicts: name, tr_common, tr_y, te_common, te_y, found, has_proto
    print("Loading datasets and extracting shared features:")
    for spec in DATASETS:
        try:
            tr_df, te_df, lcol, normal = load_dataset(spec)
        except FileNotFoundError:
            print(f"  [{spec['name']}] FILE NOT FOUND -> skipped (edit DATASETS or remove it).")
            continue
        trc, try_, f1set, p1 = extract_common(tr_df, lcol, normal, spec["name"] + ":train")
        tec, tey, f2set, p2 = extract_common(te_df, lcol, normal, spec["name"] + ":test")
        clients.append(dict(name=spec["name"], trc=trc, try_=try_, tec=tec, tey=tey,
                            found=f1set & f2set, has_proto=p1 and p2))
    if len(clients) < 2:
        raise SystemExit("Need at least 2 datasets with data. Check the DATASETS paths.")

    # ---- agree on the GLOBAL shared schema (features ALL clients have) ----
    numeric_cols = [f for f in ALIASES if all(f in c["found"] for c in clients)]
    has_proto_global = all(c["has_proto"] for c in clients)
    if not numeric_cols:
        raise SystemExit("No numeric feature is shared by ALL datasets. Can't build a common model.")
    print(f"\nGLOBAL shared schema: {numeric_cols}" + (" + protocol(one-hot)" if has_proto_global else ""))

    # ---- build matrices; fit ONE scaler on pooled NORMAL training rows ----
    for c in clients:
        c["Xtr_raw"] = build_features(c["trc"], numeric_cols, has_proto_global)
        c["Xte_raw"] = build_features(c["tec"], numeric_cols, has_proto_global)
    n_num = len(numeric_cols)
    pool_norm = np.vstack([c["Xtr_raw"][c["try_"] == 0] for c in clients])
    scaler = StandardScaler().fit(pool_norm[:, :n_num])   # scale numeric part only

    def scale(X):
        X = X.copy()
        if n_num:
            X[:, :n_num] = scaler.transform(X[:, :n_num])
        return X.astype("float32")

    for c in clients:
        c["Xtr_norm"] = scale(c["Xtr_raw"][c["try_"] == 0])   # autoencoder trains on NORMAL only
        c["Xtr_all"] = scale(c["Xtr_raw"])                    # classifier trains on ALL (labelled)
        c["Xte"] = scale(c["Xte_raw"])
    input_dim = clients[0]["Xtr_norm"].shape[1]
    print(f"MODEL = {args.model} | input_dim = {input_dim} | clients = {[c['name'] for c in clients]}")
    print(f"strategies = {list(STRATEGIES)} | rounds = {args.rounds}\n")

    # ---- train each strategy globally, then test on each dataset ----
    rows = []
    for sname, cfg in STRATEGIES.items():
        t0 = time.time()
        if args.model == "ann":
            model = train_federated_sup(cfg, [c["Xtr_all"] for c in clients],
                                        [c["try_"] for c in clients], input_dim,
                                        args.rounds, args.local_epochs, args.batch_size, args.seed)
        else:
            model = train_federated(cfg, [c["Xtr_norm"] for c in clients], input_dim,
                                    args.rounds, args.local_epochs, args.batch_size, args.seed)
        dt = time.time() - t0
        print(f"== {sname} (trained global {args.model} in {dt:.0f}s) ==")
        for c in clients:
            m = (evaluate_sup(model, c["Xtr_all"], c["try_"], c["Xte"], c["tey"])
                 if args.model == "ann"
                 else evaluate(model, c["Xtr_norm"], c["Xte"], c["tey"]))
            m.update(strategy=sname, dataset=c["name"], train_time_s=round(dt, 1))
            rows.append(m)
            print(f"   test on {c['name']:>8} | F1 {m['f1']:.4f} acc {m['accuracy']:.4f} "
                  f"AUC {m['roc_auc']:.4f} | thr {m.get('threshold', 0.5):.3f}")
        print()

    df = pd.DataFrame(rows)[["strategy", "dataset", "accuracy", "precision",
                             "recall", "f1", "roc_auc", "threshold", "train_time_s"]]
    csv_path = os.path.join(OUT_DIR, "crossdomain_results.csv")
    df.round(4).to_csv(csv_path, index=False)

    # chart: grouped bars of F1 per dataset, one group of 3 strategies
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dsets = [c["name"] for c in clients]
        x = np.arange(len(dsets)); w = 0.8 / len(STRATEGIES)
        fig, ax = plt.subplots(figsize=(1.6 * len(dsets) + 4, 5))
        for i, s in enumerate(STRATEGIES):
            vals = [df[(df.strategy == s) & (df.dataset == d)]["f1"].values[0] for d in dsets]
            ax.bar(x + i * w, vals, w, label=s, color=COLORS[s])
        ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(dsets)
        ax.set_ylim(0, 1); ax.set_ylabel("F1 (test)")
        ax.set_title("Cross-domain federated IDS — F1 per dataset (global model)")
        ax.grid(alpha=0.3, axis="y"); ax.legend()
        png = os.path.join(OUT_DIR, "crossdomain_chart.png")
        fig.tight_layout(); fig.savefig(png, dpi=140); plt.close(fig)
    except Exception as e:
        png = None; print(f"(chart skipped: {e})")

    try:
        xlsx = os.path.join(OUT_DIR, "crossdomain_results.xlsx")
        with pd.ExcelWriter(xlsx, engine="openpyxl") as wtr:
            df.round(4).to_excel(wtr, sheet_name="results", index=False)
            piv = df.pivot(index="dataset", columns="strategy", values="f1")
            piv.round(4).to_excel(wtr, sheet_name="F1_matrix")
            if png:
                from openpyxl.drawing.image import Image as XLImage
                ws = wtr.book.create_sheet("Chart"); ws.add_image(XLImage(png), "A1")
    except Exception as e:
        print(f"(Excel skipped: {e})")

    print("Summary (mean F1 across datasets):")
    for s in STRATEGIES:
        print(f"  {s:>8}: {df[df.strategy == s]['f1'].mean():.4f}")
    print(f"\nSaved in {OUT_DIR}: crossdomain_results.csv, crossdomain_chart.png, crossdomain_results.xlsx")


if __name__ == "__main__":
    main()
