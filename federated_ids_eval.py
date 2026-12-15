"""
Federated IDS evaluation on ANY labelled network dataset.
=========================================================

Runs the autoencoder-based federated intrusion detector (the core project model)
with THREE aggregation strategies -- FedAvg, FedUA, FedAvgM -- on whatever
dataset you point it at (medical / bank / school / defence / IoT, etc.).

It is deliberately generic: you give it a CSV (or a train+test pair), tell it
which column is the label, and it does the rest -- one-hot encodes text columns,
standardizes, builds a "normal traffic only" training set for the autoencoder,
splits the normal data across federated clients, trains, and reports
accuracy / precision / recall / F1 / ROC-AUC / training-time for each strategy.
It writes a CSV, a chart, and an Excel file.

--------------------------------------------------------------------------
HOW TO RUN
--------------------------------------------------------------------------
Dependencies (install once):
    python -m pip install numpy pandas scikit-learn tensorflow matplotlib openpyxl

Single CSV (the script makes its own train/test split):
    python federated_ids_eval.py --csv path/to/dataset.csv --label_col label --name medical

Separate train and test CSVs (e.g. UNSW-NB15):
    python federated_ids_eval.py --train_csv UNSW_NB15_training-set.csv \
        --test_csv UNSW_NB15_testing-set.csv --label_col label --name defence

Tell it what counts as NORMAL traffic if it can't guess (case-insensitive):
    --normal_label normal        # or benign, BENIGN, 0, etc.

Drop leaky/id columns (IPs, ports, timestamps, flow ids) so the model can't cheat:
    --drop_cols id srcip dstip sport dsport stime ltime

Other knobs:  --clients 5   --rounds 15   --local_epochs 1   --quick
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
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score,
)

# ---- the 3 strategies you asked for ----
STRATEGIES = {
    "FedAvg":  dict(weighting="size",  server="replace"),
    "FedUA":   dict(weighting="fedua", server="replace"),
    "FedAvgM": dict(weighting="size",  server="momentum", beta=0.9, server_lr=0.5),
}
COLORS = {"FedAvg": "#888780", "FedUA": "#534AB7", "FedAvgM": "#1D9E75"}

# label strings commonly used to mean "normal / benign traffic"
NORMAL_HINTS = {"normal", "benign", "0", "0.0", "legitimate", "background", "none", "no"}


# ============================ model (autoencoder) ============================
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


def recon_error(model, X):
    r = model.predict(X, batch_size=4096, verbose=0)
    return np.mean(np.square(X - r), axis=1)


def make_train_step(model, opt):
    @tf.function
    def step(x):
        with tf.GradientTape() as tape:
            recon = model(x, training=True)
            loss = tf.reduce_mean(tf.square(x - recon))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return step


def local_train(model, step_fn, global_weights, X, epochs, bs, rng):
    model.set_weights(global_weights)
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            step_fn(tf.convert_to_tensor(X[order[s:s + bs]], tf.float32))
    return model.get_weights()


# ============================ federated aggregation ============================
def weighted_avg(client_weights, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(cw[l] * wi for cw, wi in zip(client_weights, w))
            for l in range(len(client_weights[0]))]


def fedua_weights(losses, temp, eps=1e-6):
    # FedUA: clients with LOWER validation loss get MORE weight (inverse-loss softmax)
    s = 1.0 / (np.asarray(losses, float) + eps)
    z = s / temp; z = z - z.max()
    e = np.exp(z); return e / e.sum()


def server_update(cfg, global_w, aggregated, state):
    if cfg["server"] == "replace":          # FedAvg / FedUA
        return aggregated
    if cfg["server"] == "momentum":         # FedAvgM
        beta, lr = cfg["beta"], cfg.get("server_lr", 1.0)
        delta = [a - g for a, g in zip(aggregated, global_w)]
        if state.get("v") is None:
            state["v"] = [np.zeros_like(d) for d in delta]
        state["v"] = [beta * v + d for v, d in zip(state["v"], delta)]
        return [g + lr * v for g, v in zip(global_w, state["v"])]
    raise ValueError(cfg["server"])


def score(model, client_data, X_test, y_test):
    # threshold = mean over clients of the 95th-percentile normal reconstruction error
    thr = float(np.mean([np.percentile(recon_error(model, X), 95) for X in client_data]))
    err = recon_error(model, X_test)
    pred = (err > thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, err)),
    }


def run_strategy(cfg, client_data, X_test, y_test, input_dim, rounds, epochs, bs, seed):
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
        for X, Xval in zip(client_data, val):
            cw.append(local_train(model, step_fn, global_w, X, epochs, bs, rng))
            losses.append(float(np.mean(recon_error(model, Xval))))
        if cfg["weighting"] == "size":
            aw = np.asarray(sizes, float); aw = aw / aw.sum()
        else:
            temp = max(np.std(1.0 / (np.array(losses) + 1e-6)), 1e-6)
            aw = fedua_weights(losses, temp)
        global_w = server_update(cfg, global_w, weighted_avg(cw, aw), state)
        model.set_weights(global_w)
    dt = time.time() - t0
    m = score(model, client_data, X_test, y_test)
    m["time_s"] = dt
    return m


# ============================ generic data loading ============================
def read_any(path):
    """Read a CSV or an Excel file (.xlsx/.xls) into a DataFrame."""
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def guess_normal_label(series):
    """Pick the value that most likely means 'normal/benign traffic'."""
    vals = series.astype(str).str.strip()
    for v in vals.unique():
        if v.lower() in NORMAL_HINTS:
            return v
    # fall back to the single most common value (usually benign in IDS data)
    return vals.value_counts().idxmax()


def prepare(df_train, df_test, label_col, normal_label, drop_cols, seed):
    """Return (X_train_normal, X_test, y_test) as float32 arrays, aligned & scaled."""
    for df in (df_train, df_test):
        df.columns = [str(c).strip() for c in df.columns]
    if label_col not in df_train.columns:
        raise SystemExit(f"--label_col '{label_col}' not found. Columns are:\n{list(df_train.columns)}")

    if normal_label is None:
        normal_label = guess_normal_label(df_train[label_col])
        print(f"  (auto-detected NORMAL label = '{normal_label}'; override with --normal_label)")

    def split_xy(df):
        y = (df[label_col].astype(str).str.strip().str.lower()
             != str(normal_label).strip().lower()).astype(int).values   # 1 = attack
        drop = [c for c in ([label_col] + list(drop_cols)) if c in df.columns]
        X = df.drop(columns=drop)
        return X, y

    Xtr_df, ytr = split_xy(df_train)
    Xte_df, yte = split_xy(df_test)

    # one-hot encode text columns, aligning train & test to the same columns
    obj = list(Xtr_df.select_dtypes(include="object").columns)
    Xtr_df = pd.get_dummies(Xtr_df, columns=obj, dummy_na=False)
    Xte_df = pd.get_dummies(Xte_df, columns=obj, dummy_na=False)
    Xte_df = Xte_df.reindex(columns=Xtr_df.columns, fill_value=0)

    # clean inf / NaN, then standardize using the TRAINING stats
    def clean(a):
        a = a.replace([np.inf, -np.inf], np.nan)
        return a
    Xtr_df, Xte_df = clean(Xtr_df), clean(Xte_df)
    med = Xtr_df.median(numeric_only=True)
    Xtr_df = Xtr_df.fillna(med).fillna(0.0)
    Xte_df = Xte_df.fillna(med).fillna(0.0)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr_df.astype("float32"))
    Xte = scaler.transform(Xte_df.astype("float32")).astype("float32")

    X_train_normal = Xtr[ytr == 0].astype("float32")   # autoencoder trains on NORMAL only
    if len(X_train_normal) < 50:
        raise SystemExit("Too few normal rows to train on. Check --label_col / --normal_label.")
    print(f"  normal train rows: {len(X_train_normal):,} | test rows: {len(Xte):,} "
          f"(attack ratio {yte.mean():.3f}) | features: {Xtr.shape[1]}")
    return X_train_normal, Xte, yte


def load_frames(args):
    """Load into (df_train, df_test). One CSV -> split; two CSVs -> use as given."""
    if args.train_csv and args.test_csv:
        return read_any(args.train_csv), read_any(args.test_csv)
    if not args.csv:
        raise SystemExit("Give either --csv, or both --train_csv and --test_csv.")
    df = read_any(args.csv)
    df.columns = [str(c).strip() for c in df.columns]
    # split so the TEST set keeps attacks; train side keeps only normal (added in prepare)
    rng = np.random.default_rng(args.seed)
    normal_mask = (df[args.label_col].astype(str).str.strip().str.lower()
                   == str(args.normal_label or guess_normal_label(df[args.label_col])).strip().lower())
    norm_idx = np.where(normal_mask.values)[0]
    rng.shuffle(norm_idx)
    cut = int(0.6 * len(norm_idx))
    train_idx = norm_idx[:cut]                                   # 60% of normal -> training
    test_idx = np.concatenate([norm_idx[cut:], np.where(~normal_mask.values)[0]])  # rest + all attacks
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def partition_iid(X, n_clients, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return [X[p] for p in np.array_split(idx, n_clients)]


# ============================ chart ============================
def make_chart(df, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(df.index)
    metrics = ("accuracy", "f1", "roc_auc")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(metrics)); width = 0.8 / len(names)
    for i, nm in enumerate(names):
        ax[0].bar(x + i * width, [df.loc[nm, m] for m in metrics], width,
                  label=nm, color=COLORS.get(nm))
    ax[0].set_xticks(x + 0.4 - width / 2); ax[0].set_xticklabels(metrics)
    ax[0].set_ylim(0, 1); ax[0].set_title(f"{title}: detection scores")
    ax[0].grid(alpha=0.3, axis="y"); ax[0].legend(fontsize=9)
    ax[1].bar(names, [df.loc[nm, "time_s"] for nm in names],
              color=[COLORS.get(n) for n in names])
    ax[1].set_ylabel("seconds"); ax[1].set_title(f"{title}: training time")
    ax[1].grid(alpha=0.3, axis="y")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ============================ main ============================
def main():
    ap = argparse.ArgumentParser(description="Federated IDS (autoencoder) on any labelled network CSV.")
    ap.add_argument("--csv", default=None, help="single dataset CSV (script makes the train/test split)")
    ap.add_argument("--train_csv", default=None)
    ap.add_argument("--test_csv", default=None)
    ap.add_argument("--label_col", required=True, help="name of the label column")
    ap.add_argument("--normal_label", default=None,
                    help="value that means normal/benign (auto-detected if omitted)")
    ap.add_argument("--drop_cols", nargs="*", default=[],
                    help="columns to drop (IPs, ports, ids, timestamps...)")
    ap.add_argument("--name", default="dataset", help="short name used for the output folder/files")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="tiny settings to check it runs")
    args = ap.parse_args()

    if args.quick:
        args.rounds, args.local_epochs, args.clients = 3, 1, 3

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"output_{args.name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Dataset: {args.name}")
    df_train, df_test = load_frames(args)
    Xn, Xte, yte = prepare(df_train, df_test, args.label_col,
                           args.normal_label, args.drop_cols, args.seed)
    clients = partition_iid(Xn, args.clients, args.seed)
    print(f"Strategies: {', '.join(STRATEGIES)} | clients {args.clients} | rounds {args.rounds}\n")

    rows = []
    for name, cfg in STRATEGIES.items():
        m = run_strategy(cfg, clients, Xte, yte, Xn.shape[1],
                         args.rounds, args.local_epochs, args.batch_size, args.seed)
        m["strategy"] = name
        rows.append(m)
        print(f"  {name:>8} | F1 {m['f1']:.4f} acc {m['accuracy']:.4f} "
              f"prec {m['precision']:.4f} rec {m['recall']:.4f} AUC {m['roc_auc']:.4f} | {m['time_s']:.0f}s")

    dfres = pd.DataFrame(rows).set_index("strategy")[
        ["accuracy", "precision", "recall", "f1", "roc_auc", "time_s"]]
    csv_path = os.path.join(out_dir, f"{args.name}_results.csv")
    dfres.round(4).to_csv(csv_path)
    png_path = os.path.join(out_dir, f"{args.name}_chart.png")
    try:
        make_chart(dfres, args.name, png_path)
    except Exception as e:
        png_path = None
        print(f"  (chart skipped: {e})")
    xlsx_path = os.path.join(out_dir, f"{args.name}_results.xlsx")
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
            dfres.round(4).to_excel(w, sheet_name=args.name[:31] or "results")
            if png_path:
                from openpyxl.drawing.image import Image as XLImage
                ws = w.book.create_sheet("Chart")
                ws.add_image(XLImage(png_path), "A1")
    except Exception as e:
        print(f"  (Excel skipped: {e})")

    print(f"\nBest F1: {dfres['f1'].idxmax()} ({dfres['f1'].max():.4f})")
    print(f"Saved in {out_dir}: {os.path.basename(csv_path)}, "
          f"{args.name}_chart.png, {args.name}_results.xlsx")


if __name__ == "__main__":
    main()
