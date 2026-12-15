# Plain Federated Learning — NSL-KDD Autoencoder IDS

One self-contained script that trains the Phase 1 autoencoder across several
simulated clients using plain federated learning. Nothing extra: no FedProx,
no quality weighting, no poisoning filter, no differential privacy, no
encryption. Just: split data across clients, train locally, average the
weights each round.

## Requirements

Same as Phase 1, plus nothing new:

```
pip install tensorflow scikit-learn numpy matplotlib
```

(No Flower needed — this is written in plain TensorFlow so it runs the same
everywhere.)

## Steps to run

1. Make sure Phase 1 preprocessing has been run, so these files exist in `data/`:
   `X_train_normal.npy`, `X_test.npy`, `y_test.npy`
   (if not: `python src/preprocess.py` from the project root first)

2. From the project root, run:
   ```
   python federated_plain/federated_plain.py
   ```

3. Optional settings:
   ```
   python federated_plain/federated_plain.py --clients 5 --rounds 20 --local_epochs 3
   ```
   | flag | default | meaning |
   |------|---------|---------|
   | `--clients` | 5 | number of simulated clients |
   | `--rounds` | 20 | federated communication rounds |
   | `--local_epochs` | 3 | local training epochs per client per round |
   | `--batch_size` | 128 | local batch size |
   | `--seed` | 42 | reproducibility |

## What it prints

A line per round (accuracy, precision, recall, F1, ROC-AUC on KDDTest+),
then a final summary block with the confusion matrix and the model's
parameter count.

## What it saves (into `federated_plain/output/`)

- `metrics.json` — full config, parameter count, final metrics, per-round history
- `global_model.keras` — the trained global model
- `convergence.png` — a plot of the metrics across rounds

## How it works (one paragraph)

The normal-traffic training records are split evenly at random across the
clients. Each round, every client starts from the current global model,
trains on its own local data for a few epochs, and sends back only its
updated weights — never any raw data. The server averages those weights
(weighted by each client's number of records) to form the next global model.
The anomaly threshold is set from each client's own 95th-percentile
reconstruction error, averaged — again, only a single number per client is
shared, never data.

## Reference numbers from a test run

5 clients, 20 rounds, 3 local epochs, seed 42, on CPU (~2-3 min):
accuracy ~0.86, precision ~0.93, recall ~0.82, F1 ~0.87, ROC-AUC ~0.95,
21,066 parameters. These move a little round to round and with the seed —
treat them as a ballpark, not exact targets.
