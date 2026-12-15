"""
Heterogeneous federated IDS: per-dataset INPUT LAYER + shared BACKBONE.
=======================================================================

Each dataset (client) keeps ALL of its own features and has its own private
input layer that maps them into a common 32-number representation. On top sits
a SHARED backbone that does the detection. During federated training, every
client trains its own input layer + the shared backbone, but only the BACKBONE
weights are aggregated across clients (FedAvg / FedUA / FedAvgM). The input
layers stay local, because each dataset has a different number of features.

      KDD(122)   UNSW(42)   CIC(80)   Medical(N)
         |          |         |          |
     [input]    [input]   [input]    [input]      <- private per dataset (NOT shared)
       122->32    42->32    80->32     N->32
         \\_________\\________/__________/
                        |  (common 32-dim space)
                  [SHARED BACKBONE]  32->16->1     <- aggregated across clients
                        |
                     attack? (0/1)

This is the "personalization layers" idea from federated learning: keep part of
the network local (here the input layer) and share the rest. It lets every
domain use its full feature set while still collaborating through the backbone.

HOW TO RUN
    python -m pip install numpy pandas scikit-learn tensorflow matplotlib openpyxl
    python federated_heterogeneous.py --quick
    python federated_heterogeneous.py --rounds 25
Output (output_hetero/): per-dataset results CSV, chart, Excel.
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_hetero")
REP_DIM = 32   # size of the common representation the input layers map into

# ====================== EDIT: one entry per dataset (client) ======================
# drop_cols = identifier/leakage columns to remove (IPs, ports, ids, timestamps,
# and any column that directly names the attack).
DATASETS = [
    dict(name="kdd", kdd=True, train="data/KDDTrain+.txt", test="data/KDDTest+.txt",
         normal_label="normal", drop_cols=["difficulty"]),
    dict(name="defence", train="UNSW_NB15_training-set.csv", test="UNSW_NB15_testing-set.csv",
         label_col="label", normal_label="0", drop_cols=["id", "attack_cat"]),
    dict(name="school", csv="cicids2017_all.csv", label_col="Label", normal_label="BENIGN",
         drop_cols=["Flow ID", "Source IP", "Destination IP", "Timestamp", "Fwd Header Length.1"]),
    dict(name="medical", csv="wustl-ehms-2020_with_attacks_categories.csv", label_col="Label",
         normal_label="0", drop_cols=["SrcAddr", "DstAddr", "SrcMac", "DstMac", "Sport", "Dport",
                                      "Packet_num", "Attack Category"]),
    dict(name="iot", csv="train_test_network.csv", label_col="label", normal_label="0",
         drop_cols=["ts", "src_ip", "dst_ip", "src_port", "dst_port", "type"]),
]

STRATEGIES = {
    "FedAvg":  dict(weighting="size",  server="replace"),
    "FedUA":   dict(weighting="fedua", server="replace"),
    "FedAvgM": dict(weighting="size",  server="momentum", beta=0.9, server_lr=0.5),
}
COLORS = {"FedAvg": "#888780", "FedUA": "#534AB7", "FedAvgM": "#1D9E75"}
MAX_CARD = 200   # drop any text column with more unique values than this (ids/IPs)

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


# ============================ data prep (full features per dataset) ============================
def read_any(path):
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if low.endswith(".txt"):
        return pd.read_csv(path, header=None, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _load_raw(spec):
    """Return (train_df, test_df, label_col, normal_label)."""
    if spec.get("kdd"):
        tr = pd.read_csv(spec["train"], header=None, low_memory=False)
        te = pd.read_csv(spec["test"], header=None, low_memory=False)
        for d in (tr, te):
            d.columns = KDD_COLS[: d.shape[1]]
        return tr, te, "label", "normal"
    if spec.get("train") and spec.get("test"):
        return read_any(spec["train"]), read_any(spec["test"]), spec["label_col"], spec["normal_label"]
    df = read_any(spec["csv"]); df.columns = [str(c).strip() for c in df.columns]
    lc = {c.lower(): c for c in df.columns}
    lcol = spec["label_col"] if spec["label_col"] in df.columns else lc.get(spec["label_col"].lower())
    y = (df[lcol].astype(str).str.strip().str.lower() != str(spec["normal_label"]).strip().lower())
    tr, te = train_test_split(df, test_size=0.3, random_state=42, stratify=y)
    return tr.reset_index(drop=True), te.reset_index(drop=True), lcol, spec["normal_label"]


def prep_client(spec):
    tr, te, lcol, normal = _load_raw(spec)
    for d in (tr, te):
        d.columns = [str(c).strip() for c in d.columns]
    if lcol not in tr.columns:
        lcol = {c.lower(): c for c in tr.columns}.get(lcol.lower(), lcol)

    def split_xy(df):
        y = (df[lcol].astype(str).str.strip().str.lower()
             != str(normal).strip().lower()).astype(int).values
        drop = [c for c in ([lcol] + spec.get("drop_cols", [])) if c in df.columns]
        return df.drop(columns=drop), y

    Xtr, ytr = split_xy(tr)
    Xte, yte = split_xy(te)

    # drop high-cardinality text columns (ids/IPs that slipped past drop_cols)
    for c in list(Xtr.select_dtypes(include="object").columns):
        if Xtr[c].nunique() > MAX_CARD:
            Xtr = Xtr.drop(columns=[c]); Xte = Xte.drop(columns=[c], errors="ignore")

    obj = list(Xtr.select_dtypes(include="object").columns)
    Xtr = pd.get_dummies(Xtr, columns=obj, dummy_na=False)
    Xte = pd.get_dummies(Xte, columns=obj, dummy_na=False)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)

    Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
    Xte = Xte.replace([np.inf, -np.inf], np.nan)
    med = Xtr.median(numeric_only=True)
    Xtr = Xtr.fillna(med).fillna(0.0); Xte = Xte.fillna(med).fillna(0.0)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr.astype("float32")).astype("float32")
    Xte = scaler.transform(Xte.astype("float32")).astype("float32")
    print(f"  [{spec['name']}] features={Xtr.shape[1]:>4} | train={len(Xtr):>7,} "
          f"(attack {ytr.mean():.2f}) | test={len(Xte):>7,} (attack {yte.mean():.2f})")
    return dict(name=spec["name"], Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, dim=Xtr.shape[1])


# ============================ model: input layer + shared backbone ============================
def build_client_model(native_dim):
    inp = keras.Input(shape=(native_dim,))
    h = layers.Dense(REP_DIM, activation="relu", name="proj")(inp)          # PRIVATE input layer
    h = layers.Dropout(0.3)(h)
    b = layers.Dense(16, activation="relu", name="bb1")(h)                  # SHARED
    out = layers.Dense(1, activation="sigmoid", name="bb2")(b)              # SHARED
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return m


def get_backbone(m):
    return m.get_layer("bb1").get_weights() + m.get_layer("bb2").get_weights()


def set_backbone(m, w):
    m.get_layer("bb1").set_weights(w[:2]); m.get_layer("bb2").set_weights(w[2:])


# ============================ federated aggregation (backbone only) ============================
def weighted_avg(cw, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(c[l] * wi for c, wi in zip(cw, w)) for l in range(len(cw[0]))]


def fedua_weights(losses, eps=1e-6):
    # scale-robust: weight by RELATIVE (standardized) loss so one domain can't hog
    L = np.asarray(losses, float)
    Ls = (L - L.mean()) / (L.std() + eps)
    z = -Ls; z = z - z.max()
    e = np.exp(z); return e / e.sum()


def server_update(cfg, gw, agg, state):
    if cfg["server"] == "replace":
        return agg
    beta, lr = cfg["beta"], cfg.get("server_lr", 1.0)
    delta = [a - g for a, g in zip(agg, gw)]
    if state.get("v") is None:
        state["v"] = [np.zeros_like(d) for d in delta]
    state["v"] = [beta * v + (1 - beta) * d for v, d in zip(state["v"], delta)]
    return [g + lr * v for g, v in zip(gw, state["v"])]


def best_f1_threshold(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[min(int(np.nanargmax(f1[:-1])), len(thr) - 1)]) if len(thr) else 0.5


def bce_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run_strategy(cfg, clients, rounds, epochs, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    models = [build_client_model(c["dim"]) for c in clients]
    global_bb = get_backbone(models[0])
    sizes = [len(c["Xtr"]) for c in clients]
    state = {}
    for _ in range(rounds):
        bws, losses = [], []
        for m, c in zip(models, clients):
            set_backbone(m, global_bb)                      # load shared backbone
            m.fit(c["Xtr"], c["ytr"], epochs=epochs, batch_size=bs, verbose=0)
            bws.append(get_backbone(m))                     # read updated backbone
            nval = max(1, len(c["Xtr"]) // 5)
            p = m.predict(c["Xtr"][:nval], batch_size=4096, verbose=0).ravel()
            losses.append(bce_loss(c["ytr"][:nval], p))
        aw = (np.asarray(sizes, float) / sum(sizes) if cfg["weighting"] == "size"
              else fedua_weights(losses))
        global_bb = server_update(cfg, global_bb, weighted_avg(bws, aw), state)
    # final: each client keeps its own input layer + the final shared backbone
    for m in models:
        set_backbone(m, global_bb)
    return models


def evaluate(model, c):
    p_tr = model.predict(c["Xtr"], batch_size=4096, verbose=0).ravel()
    thr = best_f1_threshold(c["ytr"], p_tr)
    p = model.predict(c["Xte"], batch_size=4096, verbose=0).ravel()
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(c["yte"], pred)),
        "precision": float(precision_score(c["yte"], pred, zero_division=0)),
        "recall": float(recall_score(c["yte"], pred, zero_division=0)),
        "f1": float(f1_score(c["yte"], pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(c["yte"], p)) if len(np.unique(c["yte"])) > 1 else float("nan"),
        "threshold": round(thr, 4),
    }


# ============================ main ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.rounds, args.local_epochs = 3, 1
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Preparing datasets (full features each):")
    clients = []
    for spec in DATASETS:
        try:
            clients.append(prep_client(spec))
        except FileNotFoundError:
            print(f"  [{spec['name']}] file not found -> skipped")
    if len(clients) < 2:
        raise SystemExit("Need at least 2 datasets. Check the DATASETS paths.")
    print(f"\nShared backbone over common {REP_DIM}-dim space | clients: {[c['name'] for c in clients]}")
    print(f"strategies = {list(STRATEGIES)} | rounds = {args.rounds}\n")

    rows = []
    for sname, cfg in STRATEGIES.items():
        t0 = time.time()
        models = run_strategy(cfg, clients, args.rounds, args.local_epochs, args.batch_size, args.seed)
        dt = time.time() - t0
        print(f"== {sname} (trained in {dt:.0f}s) ==")
        for m, c in zip(models, clients):
            r = evaluate(m, c); r.update(strategy=sname, dataset=c["name"], train_time_s=round(dt, 1))
            rows.append(r)
            print(f"   {c['name']:>8} | F1 {r['f1']:.4f} acc {r['accuracy']:.4f} "
                  f"AUC {r['roc_auc']:.4f} | thr {r['threshold']:.3f}")
        print()

    df = pd.DataFrame(rows)[["strategy", "dataset", "accuracy", "precision",
                             "recall", "f1", "roc_auc", "threshold", "train_time_s"]]
    df.round(4).to_csv(os.path.join(OUT_DIR, "hetero_results.csv"), index=False)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dsets = [c["name"] for c in clients]
        x = np.arange(len(dsets)); w = 0.8 / len(STRATEGIES)
        fig, ax = plt.subplots(figsize=(1.6 * len(dsets) + 4, 5))
        for i, s in enumerate(STRATEGIES):
            vals = [df[(df.strategy == s) & (df.dataset == d)]["f1"].values[0] for d in dsets]
            ax.bar(x + i * w, vals, w, label=s, color=COLORS[s])
        ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(dsets); ax.set_ylim(0, 1)
        ax.set_ylabel("F1 (test)"); ax.grid(alpha=0.3, axis="y"); ax.legend()
        ax.set_title("Heterogeneous federated IDS (per-dataset input layer + shared backbone)")
        png = os.path.join(OUT_DIR, "hetero_chart.png")
        fig.tight_layout(); fig.savefig(png, dpi=140); plt.close(fig)
    except Exception as e:
        png = None; print(f"(chart skipped: {e})")

    try:
        with pd.ExcelWriter(os.path.join(OUT_DIR, "hetero_results.xlsx"), engine="openpyxl") as wtr:
            df.round(4).to_excel(wtr, sheet_name="results", index=False)
            df.pivot(index="dataset", columns="strategy", values="f1").round(4).to_excel(wtr, sheet_name="F1_matrix")
            if png:
                from openpyxl.drawing.image import Image as XLImage
                wtr.book.create_sheet("Chart").add_image(XLImage(png), "A1")
    except Exception as e:
        print(f"(Excel skipped: {e})")

    print("Mean F1 across datasets:")
    for s in STRATEGIES:
        print(f"  {s:>8}: {df[df.strategy == s]['f1'].mean():.4f}")
    print(f"\nSaved in {OUT_DIR}: hetero_results.csv, hetero_chart.png, hetero_results.xlsx")


if __name__ == "__main__":
    main()
