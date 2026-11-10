# Federated Network Intrusion Detection (NSL-KDD Autoencoder)

A privacy-preserving **network intrusion detection system (IDS)** built on an
autoencoder anomaly detector, trained with **federated learning** so multiple
simulated organizations can jointly train one model without sharing their raw
traffic. Includes a comparison of several federated aggregation strategies
(FedAvg, FedProx, FedAvgM, FedAdam) and an implementation of a loss-aware
aggregation method (**FedUA**) adapted from recent research.

> Academic / learning project. All traffic comes from the NSL-KDD benchmark,
> so multiple "organizations" are *simulated* from one dataset rather than
> being genuinely separate networks.

## How it works

1. An **autoencoder** is trained only on *normal* network traffic. It learns to
   reconstruct normal patterns; attack traffic reconstructs poorly, and that
   high **reconstruction error** is the anomaly signal.
2. In the **federated** setup, the normal traffic is split across N clients.
   Each client trains locally and shares only model **weights** — never raw
   data. The server averages the weights into a global model each round.
3. Several aggregation strategies are compared to see which handles
   heterogeneous (non-identical) clients best.

## Repository contents

| File | What it does |
|------|--------------|
| `preprocess.py` | Turns the raw NSL-KDD text files into the `.npy` arrays the scripts use (also saves per-row service labels for the service split). |
| `federated_plain.py` | Plain federated learning (FedAvg) — the baseline. |
| `fedavg_variants.py` | Compares 5 aggregation strategies: FedAvg, FedAvg-Equal, FedProx, FedAvgM, FedAdam. |
| `fedua_paper.py` | FedUA (loss-aware aggregation, adapted from Wang et al., IEEE TMC 2026) vs FedAvg vs FedProx, with IID / non-IID / **service** (bank-vs-school) client splits. |

All scripts are self-contained (the model is defined inline) and take a
`--data_dir` argument pointing at the folder with the `.npy` files.

## Setup

```bash
pip install -r requirements.txt
```

Download the NSL-KDD raw files `KDDTrain+.txt` and `KDDTest+.txt`
(e.g. from https://github.com/jmnwong/NSL-KDD-Dataset) and put them in a
`data/` folder, then generate the preprocessed arrays:

```bash
python preprocess.py --data_dir ./data
```

## Running

```bash
# Baseline plain federated learning (FedAvg)
python federated_plain.py --data_dir ./data

# Compare the FedAvg family on one graph
python fedavg_variants.py --data_dir ./data

# FedUA vs FedAvg / FedProx, with a realistic "bank vs school" client split
python fedua_paper.py --data_dir ./data --partition service
```

Each script prints per-round metrics and saves a results graph + a metrics
JSON into its own `output*/` folder.

## Heterogeneity (client splits)

`fedua_paper.py` supports three ways of splitting data across clients:

- `--partition iid` — even random split (clients look alike).
- `--partition non_iid` — unequal **amounts** of data per client.
- `--partition service` — each client gets a signature traffic type
  (web / mail / remote-legacy / DNS-infra / other), simulating different kinds
  of organizations (a "bank" vs a "school"). This is the most realistic
  heterogeneity and where aggregation strategies differ most.

## Example results

FedUA vs FedAvg vs FedProx under the realistic **service (bank-vs-school)**
split:

![Service split comparison](images/fedua_comparison_service.png)

And under the **non-IID (unequal data amounts)** split:

![Non-IID comparison](images/fedua_comparison_noniid.png)

Metrics are reported on the full `KDDTest+` set: accuracy, precision, recall,
F1, and ROC-AUC. (Exact numbers vary slightly by machine/TensorFlow version
due to floating-point nondeterminism.)

## Notes & limitations

- NSL-KDD derives from 1998 simulated traffic; it is a standard benchmark but
  not representative of modern networks.
- The federated setup is a single-process *simulation* — clients are separate
  arrays, not separate machines.
- This is a research/learning project, not a production IDS.
