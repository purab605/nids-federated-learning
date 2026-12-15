"""
Heterogeneous federated IDS -- AUTOENCODER version.
===================================================

Same idea as federated_heterogeneous.py, but the shared model is an AUTOENCODER
(unsupervised) instead of a supervised classifier. Each dataset keeps all its
own features and has its own PRIVATE input layer (encoder front) and PRIVATE
output layer (decoder back), both sized to its native feature count. In the
middle sits a SHARED compressing core that is federated across clients.

   native -> [proj_in]  native->32   (PRIVATE encoder front)
          -> [bb1]      32->16        (SHARED core, the bottleneck)   <- aggregated
          -> [bb2]      16->32        (SHARED core)                   <- aggregated
          -> [proj_out] 32->native    (PRIVATE decoder back, reconstructs)

Training is unsupervised: each client trains on its NORMAL traffic only and
learns to reconstruct it; anything that reconstructs badly at test time (error
above the 95th-percentile of normal error) is flagged as an attack. Only the
shared core (bb1, bb2) weights are aggregated (FedAvg / FedUA / FedAvgM).

HOW TO RUN
    python -m pip install numpy pandas scikit-learn tensorflow matplotlib openpyxl
    python federated_heterogeneous_ae.py --quick
    python federated_heterogeneous_ae.py --rounds 25
Output (output_hetero_ae/): per-dataset results CSV, chart, Excel.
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
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output_hetero_ae")
REP_DIM = 32   # size of the common representation the private input layers map into

# ====================== EDIT: one entry per dataset (client) ======================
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


# ============================ data prep (full features per dataset) ============================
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

    Xtr, ytr = split_xy(tr)
    Xte, yte = split_xy(te)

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
    print(f"  [{spec['name']}] features={Xtr.shape[1]:>4} | normal-train="
          f"{int((ytr==0).sum()):>7,} | test={len(Xte):>7,} (attack {yte.mean():.2f})")
    return dict(name=spec["name"], Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, dim=Xtr.shape[1])


# ============================ model: private encoder/decoder + shared core ============================
def build_client_model(native_dim):
    inp = keras.Input(shape=(native_dim,))
    h = layers.Dense(REP_DIM, activation="relu", name="proj_in")(inp)       # PRIVATE encoder front
    b = layers.Dense(16, activation="relu", name="bb1")(h)                  # SHARED core (bottleneck)
    d = layers.Dense(REP_DIM, activation="relu", name="bb2")(b)             # SHARED core
    out = layers.Dense(native_dim, activation="linear", name="proj_out")(d) # PRIVATE decoder back
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def get_backbone(m):
    return m.get_layer("bb1").get_weights() + m.get_layer("bb2").get_weights()


def set_backbone(m, w):
    m.get_layer("bb1").set_weights(w[:2]); m.get_layer("bb2").set_weights(w[2:])


def recon_error(model, X):
    r = model.predict(X, batch_size=4096, verbose=0)
    return np.mean(np.square(X - r), axis=1)


# ============================ federated aggregation (shared core only) ============================
def weighted_avg(cw, w):
    w = np.asarray(w, float); w = w / w.sum()
    return [sum(c[l] * wi for c, wi in zip(cw, w)) for l in range(len(cw[0]))]


def fedua_weights(losses, eps=1e-6):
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


def run_strategy(cfg, clients, rounds, epochs, bs, seed):
    tf.keras.utils.set_random_seed(seed)
    models = [build_client_model(c["dim"]) for c in clients]
    # each client's normal-only training data (autoencoder learns "normal")
    norms = [c["Xtr"][c["ytr"] == 0] for c in clients]
    global_bb = get_backbone(models[0])
    sizes = [len(X) for X in norms]
    state = {}
    for _ in range(rounds):
        bws, losses = [], []
        for m, Xn in zip(models, norms):
            set_backbone(m, global_bb)
            m.fit(Xn, Xn, epochs=epochs, batch_size=bs, verbose=0)
            bws.append(get_backbone(m))
            nval = max(1, len(Xn) // 5)
            losses.append(float(np.mean(recon_error(m, Xn[:nval]))))
        aw = (np.asarray(sizes, float) / sum(sizes) if cfg["weighting"] == "size"
              else fedua_weights(losses))
        global_bb = server_update(cfg, global_bb, weighted_avg(bws, aw), state)
    for m in models:
        set_backbone(m, global_bb)
    return models, norms


def evaluate(model, Xnorm, c):
    thr = float(np.percentile(recon_error(model, Xnorm), 95))
    err = recon_error(model, c["Xte"])
    pred = (err > thr).astype(int)
    return {
        "accuracy": float(accuracy_score(c["yte"], pred)),
        "precision": float(precision_score(c["yte"], pred, zero_division=0)),
        "recall": float(recall_score(c["yte"], pred, zero_division=0)),
        "f1": float(f1_score(c["yte"], pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(c["yte"], err)) if len(np.unique(c["yte"])) > 1 else float("nan"),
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
    print(f"\nAUTOENCODER | shared core over {REP_DIM}->16->{REP_DIM} | clients: {[c['name'] for c in clients]}")
    print(f"strategies = {list(STRATEGIES)} | rounds = {args.rounds}\n")

    rows = []
    for sname, cfg in STRATEGIES.items():
        t0 = time.time()
        models, norms = run_strategy(cfg, clients, args.rounds, args.local_epochs, args.batch_size, args.seed)
        dt = time.time() - t0
        print(f"== {sname} (trained in {dt:.0f}s) ==")
        for m, Xn, c in zip(models, norms, clients):
            r = evaluate(m, Xn, c); r.update(strategy=sname, dataset=c["name"], train_time_s=round(dt, 1))
            rows.append(r)
            print(f"   {c['name']:>8} | F1 {r['f1']:.4f} acc {r['accuracy']:.4f} AUC {r['roc_auc']:.4f}")
        print()

    df = pd.DataFrame(rows)[["strategy", "dataset", "accuracy", "precision",
                             "recall", "f1", "roc_auc", "threshold", "train_time_s"]]
    df.round(4).to_csv(os.path.join(OUT_DIR, "hetero_ae_results.csv"), index=False)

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
        ax.set_title("Heterogeneous federated AUTOENCODER (private enc/dec + shared core)")
        png = os.path.join(OUT_DIR, "hetero_ae_chart.png")
        fig.tight_layout(); fig.savefig(png, dpi=140); plt.close(fig)
    except Exception as e:
        png = None; print(f"(chart skipped: {e})")

    try:
        with pd.ExcelWriter(os.path.join(OUT_DIR, "hetero_ae_results.xlsx"), engine="openpyxl") as wtr:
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
    print(f"\nSaved in {OUT_DIR}: hetero_ae_results.csv, hetero_ae_chart.png, hetero_ae_results.xlsx")


if __name__ == "__main__":
    main()
