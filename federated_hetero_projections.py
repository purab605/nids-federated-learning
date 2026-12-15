"""
Heterogeneous federated IDS -- compare FEATURE-PROJECTION methods.
==================================================================

Same architecture as federated_heterogeneous.py (per-dataset projection into a
common space -> SHARED backbone, only the backbone is federated), but here the
per-dataset "translator" that maps native features -> common 32-dim space can be
one of FOUR methods, so you can compare them:

    dense        a single Dense layer            (the original baseline)
    attention    multi-head SELF-ATTENTION over feature-tokens
    transformer  a full TRANSFORMER encoder block (attention + FFN + norm)
    pca          PCA reduces native features -> 32 dims (fit per dataset, not learned)

For dense/attention/transformer the projection is a private learned sub-network;
for pca it's a fixed linear transform fit on each dataset's own data. In every
case ONLY the shared backbone (bb1, bb2) is aggregated across clients
(FedAvg / FedUA / FedAvgM). Supervised ANN classifier.

HOW TO RUN
    python -m pip install numpy pandas scikit-learn tensorflow matplotlib openpyxl
    python federated_hetero_projections.py --quick                 # all 4, fast
    python federated_hetero_projections.py --rounds 25             # all 4, full
    python federated_hetero_projections.py --proj attention        # just one
Output (output_proj/): proj_results.csv, proj_summary.csv, proj_chart.png, proj_results.xlsx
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
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_proj")
REP_DIM = 32                         # common representation size
N_TOKENS, D_MODEL, N_HEADS, D_FF = 8, 16, 2, 32   # attention/transformer sizes
PROJECTIONS = ["dense", "attention", "transformer", "pca"]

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
MAX_CARD = 200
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


# ============================ data prep ============================
def read_any(path):
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if low.endswith(".txt"):
        return pd.read_csv(path, header=None, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _load_raw(spec):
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

    Xtr, ytr = split_xy(tr); Xte, yte = split_xy(te)
    for c in list(Xtr.select_dtypes(include="object").columns):
        if Xtr[c].nunique() > MAX_CARD:
            Xtr = Xtr.drop(columns=[c]); Xte = Xte.drop(columns=[c], errors="ignore")
    obj = list(Xtr.select_dtypes(include="object").columns)
    Xtr = pd.get_dummies(Xtr, columns=obj, dummy_na=False)
    Xte = pd.get_dummies(Xte, columns=obj, dummy_na=False)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    Xtr = Xtr.replace([np.inf, -np.inf], np.nan); Xte = Xte.replace([np.inf, -np.inf], np.nan)
    med = Xtr.median(numeric_only=True)
    Xtr = Xtr.fillna(med).fillna(0.0); Xte = Xte.fillna(med).fillna(0.0)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr.astype("float32")).astype("float32")
    Xte = scaler.transform(Xte.astype("float32")).astype("float32")
    # PCA version of the features (fit per dataset), padded to REP_DIM
    k = min(REP_DIM, Xtr.shape[1])
    pca = PCA(n_components=k, random_state=42).fit(Xtr)
    def to_pca(X):
        Z = pca.transform(X)
        if k < REP_DIM:
            Z = np.hstack([Z, np.zeros((len(Z), REP_DIM - k))])
        return Z.astype("float32")
    print(f"  [{spec['name']}] features={Xtr.shape[1]:>4} | train={len(Xtr):>7,} | test={len(Xte):>7,}")
    return dict(name=spec["name"], Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, dim=Xtr.shape[1],
                Xtr_pca=to_pca(Xtr), Xte_pca=to_pca(Xte))


# ============================ projection sub-networks ============================
def _tokenize(inp):
    x = layers.Dense(N_TOKENS * D_MODEL, activation="relu")(inp)
    return layers.Reshape((N_TOKENS, D_MODEL))(x)


def make_projection(inp, proj):
    if proj == "dense":
        return layers.Dense(REP_DIM, activation="relu", name="proj")(inp)
    if proj == "attention":
        x = _tokenize(inp)
        att = layers.MultiHeadAttention(num_heads=N_HEADS, key_dim=D_MODEL)(x, x)
        x = layers.GlobalAveragePooling1D()(att)
        return layers.Dense(REP_DIM, activation="relu", name="proj")(x)
    if proj == "transformer":
        x = _tokenize(inp)
        att = layers.MultiHeadAttention(num_heads=N_HEADS, key_dim=D_MODEL)(x, x)
        x = layers.LayerNormalization()(layers.Add()([x, att]))
        ff = layers.Dense(D_FF, activation="relu")(x)
        ff = layers.Dense(D_MODEL)(ff)
        x = layers.LayerNormalization()(layers.Add()([x, ff]))
        x = layers.GlobalAveragePooling1D()(x)
        return layers.Dense(REP_DIM, activation="relu", name="proj")(x)
    raise ValueError(proj)


def build_model(native_dim, proj):
    if proj == "pca":                         # input is already the 32-dim PCA output
        inp = keras.Input(shape=(REP_DIM,)); h = inp
    else:
        inp = keras.Input(shape=(native_dim,)); h = make_projection(inp, proj)
    h = layers.Dropout(0.3)(h)
    b = layers.Dense(16, activation="relu", name="bb1")(h)   # SHARED backbone
    out = layers.Dense(1, activation="sigmoid", name="bb2")(b)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return m


def get_backbone(m):
    return m.get_layer("bb1").get_weights() + m.get_layer("bb2").get_weights()


def set_backbone(m, w):
    m.get_layer("bb1").set_weights(w[:2]); m.get_layer("bb2").set_weights(w[2:])


# ============================ federated aggregation ============================
def weighted_avg(cw, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(c[l] * wi for c, wi in zip(cw, w)) for l in range(len(cw[0]))]


def fedua_weights(losses, eps=1e-6):
    L = np.asarray(losses, float); Ls = (L - L.mean()) / (L.std() + eps)
    z = -Ls; z = z - z.max(); e = np.exp(z); return e / e.sum()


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


def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def Xtrain(c, proj):
    return c["Xtr_pca"] if proj == "pca" else c["Xtr"]


def Xtest(c, proj):
    return c["Xte_pca"] if proj == "pca" else c["Xte"]


def run(cfg, clients, proj, rounds, epochs, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    models = [build_model(c["dim"], proj) for c in clients]
    global_bb = get_backbone(models[0])
    sizes = [len(c["ytr"]) for c in clients]
    state = {}
    for _ in range(rounds):
        bws, losses = [], []
        for m, c in zip(models, clients):
            set_backbone(m, global_bb)
            Xt = Xtrain(c, proj)
            m.fit(Xt, c["ytr"], epochs=epochs, batch_size=bs, verbose=0)
            bws.append(get_backbone(m))
            nval = max(1, len(Xt) // 5)
            losses.append(bce(c["ytr"][:nval], m.predict(Xt[:nval], batch_size=4096, verbose=0).ravel()))
        aw = (np.asarray(sizes, float) / sum(sizes) if cfg["weighting"] == "size" else fedua_weights(losses))
        global_bb = server_update(cfg, global_bb, weighted_avg(bws, aw), state)
    for m in models:
        set_backbone(m, global_bb)
    return models


def evaluate(model, c, proj):
    p_tr = model.predict(Xtrain(c, proj), batch_size=4096, verbose=0).ravel()
    thr = best_f1_threshold(c["ytr"], p_tr)
    p = model.predict(Xtest(c, proj), batch_size=4096, verbose=0).ravel()
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(c["yte"], pred)),
        "precision": float(precision_score(c["yte"], pred, zero_division=0)),
        "recall": float(recall_score(c["yte"], pred, zero_division=0)),
        "f1": float(f1_score(c["yte"], pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(c["yte"], p)) if len(np.unique(c["yte"])) > 1 else float("nan"),
    }


# ============================ main ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", choices=PROJECTIONS + ["all"], default="all")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.rounds, args.local_epochs = 3, 1
    os.makedirs(OUT_DIR, exist_ok=True)
    projs = PROJECTIONS if args.proj == "all" else [args.proj]

    print("Preparing datasets (full features each):")
    clients = []
    for spec in DATASETS:
        try:
            clients.append(prep_client(spec))
        except FileNotFoundError:
            print(f"  [{spec['name']}] file not found -> skipped")
    if len(clients) < 2:
        raise SystemExit("Need at least 2 datasets. Check the DATASETS paths.")
    print(f"\nProjections: {projs} | strategies: {list(STRATEGIES)} | rounds: {args.rounds}\n")

    rows = []
    for proj in projs:
        for sname, cfg in STRATEGIES.items():
            t0 = time.time()
            models = run(cfg, clients, proj, args.rounds, args.local_epochs, args.batch_size, args.seed)
            dt = time.time() - t0
            for m, c in zip(models, clients):
                r = evaluate(m, c, proj)
                r.update(projection=proj, strategy=sname, dataset=c["name"], train_time_s=round(dt, 1))
                rows.append(r)
            mean_f1 = np.mean([r["f1"] for r in rows if r["projection"] == proj and r["strategy"] == sname])
            print(f"  {proj:>11} | {sname:>8} | mean F1 {mean_f1:.4f} | {dt:.0f}s")
        print()

    df = pd.DataFrame(rows)[["projection", "strategy", "dataset", "accuracy", "precision",
                             "recall", "f1", "roc_auc", "train_time_s"]]
    df.round(4).to_csv(os.path.join(OUT_DIR, "proj_results.csv"), index=False)
    summary = df.groupby(["projection", "strategy"])["f1"].mean().round(4).reset_index()
    summary.to_csv(os.path.join(OUT_DIR, "proj_summary.csv"), index=False)

    print("==== mean F1 by projection x strategy ====")
    print(summary.pivot(index="projection", columns="strategy", values="f1").to_string())

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        piv = summary.pivot(index="projection", columns="strategy", values="f1").reindex(projs)
        ax = piv.plot(kind="bar", figsize=(2 * len(projs) + 3, 5),
                      color=["#888780", "#534AB7", "#1D9E75"])
        ax.set_ylim(0, 1); ax.set_ylabel("mean F1 across datasets")
        ax.set_title("Feature-projection method vs strategy (heterogeneous federated IDS)")
        ax.grid(alpha=0.3, axis="y"); plt.xticks(rotation=0)
        png = os.path.join(OUT_DIR, "proj_chart.png")
        plt.tight_layout(); plt.savefig(png, dpi=140); plt.close()
    except Exception as e:
        png = None; print(f"(chart skipped: {e})")

    try:
        with pd.ExcelWriter(os.path.join(OUT_DIR, "proj_results.xlsx"), engine="openpyxl") as w:
            df.round(4).to_excel(w, sheet_name="full", index=False)
            summary.pivot(index="projection", columns="strategy", values="f1").round(4).to_excel(w, sheet_name="summary")
            if png:
                from openpyxl.drawing.image import Image as XLImage
                w.book.create_sheet("Chart").add_image(XLImage(png), "A1")
    except Exception as e:
        print(f"(Excel skipped: {e})")

    best = summary.loc[summary["f1"].idxmax()]
    print(f"\nBest: {best['projection']} + {best['strategy']} (mean F1 {best['f1']:.4f})")
    print(f"Saved in {OUT_DIR}: proj_results.csv, proj_summary.csv, proj_chart.png, proj_results.xlsx")


if __name__ == "__main__":
    main()
