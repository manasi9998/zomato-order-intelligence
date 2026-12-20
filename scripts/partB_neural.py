"""Part B, Stage 3: PyTorch neural-network challenger to the Stage 2 cancellation model.

Run from the repo root:  PYTHONPATH=. python scripts/partB_neural.py   (needs scripts/partB_cancel.py to have run first)
Uses the fitted preprocessing (build_features + imputation/scaling/one-hot) of models/cancel_pipeline.joblib.
Writes: reports/partB_neural_challenger.md, models/cancel_mlp.pt

Protocol: early stopping, the learning-rate scheduler and the NN's decision threshold use only a stratified 20%
validation part of the TRAINING set; the test set is used once at the end for the comparison.
"""
import copy
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import SEED, build_features  # noqa: F401  (needed so the pickled pipeline can be loaded)
from src.reporting import Report, md_table

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
FN_COST, FP_COST = 120.0, 15.0
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8

rep = Report()
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_all, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()

# ---- same fitted preprocessing as Stage 2 (features -> impute/scale/one-hot), as dense arrays
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
pre = cancel_pipe[:-1]
X_all = np.asarray(pre.transform(train), dtype=np.float32)
X_te = np.asarray(pre.transform(test), dtype=np.float32)
n_features = X_all.shape[1]
idx_fit, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_all, random_state=SEED)
X_fit, y_fit, X_val, y_val = X_all[idx_fit], y_all[idx_fit], X_all[idx_val], y_all[idx_val]
print(f"Input features: {n_features}; fit rows {len(idx_fit)} ({int(y_fit.sum())} positives), validation rows {len(idx_val)} ({int(y_val.sum())} positives)")


# ------------------------------------------------------------------ task 17: the network
class CancelMLP(nn.Module):
    """in -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1 (logit). He initialisation on the linear layers."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)          # output layer: no batch norm, no ReLU
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)


model = CancelMLP(n_features)
dims = [n_features, 64, 32, 1]
linear_params = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
bn_params = 2 * 64 + 2 * 32
formula_count = linear_params + bn_params
torch_count = sum(p.numel() for p in model.parameters())
assert formula_count == torch_count
print(f"Parameter count by formula = {linear_params} (linear) + {bn_params} (batch norm) = {formula_count}; "
      f"sum(p.numel()) = {torch_count}: equal")

# ------------------------------------------------------------------ tasks 18-19: loss, optimiser, loop
pos_weight = torch.tensor((y_fit == 0).sum() / (y_fit == 1).sum(), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)          # sigmoid + BCE, positive class up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
gen = torch.Generator().manual_seed(SEED)
assert len(X_fit) % BATCH != 1                                   # a final batch of one row would break BatchNorm
loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=gen)
Xv_t = torch.from_numpy(X_val)


def predict_logits(m, X):
    m.eval()
    with torch.no_grad():                                         # evaluation without gradient tracking
        return m(X).numpy()


sigmoid = lambda z: 1 / (1 + np.exp(-z))
history, best_ap, best_state, best_epoch, stale, stopped_at = [], -1.0, None, 0, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    lr_now = optimizer.param_groups[0]["lr"]
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                 # 1. zero the gradients
        logits = model(xb)                    # 2. forward pass
        loss = criterion(logits, yb)          # 3. loss
        loss.backward()                       # 4. backward pass
        optimizer.step()                      # 5. optimiser step
        total += loss.item() * len(xb)
    train_loss = total / len(X_fit)
    val_ap = average_precision_score(y_val, sigmoid(predict_logits(model, Xv_t)))
    history.append({"epoch": epoch, "train loss": train_loss, "val PR-AUC": val_ap, "learning rate": lr_now})
    scheduler.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_epoch, stale = val_ap, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        stale += 1
        if stale >= PATIENCE:
            stopped_at = epoch
            break
hist = pd.DataFrame(history)
print(f"Early stopping {'triggered at epoch ' + str(stopped_at) if stopped_at else 'did not trigger (cap reached)'}; "
      f"best epoch {best_epoch} with validation PR-AUC {best_ap:.4f}; learning rates seen: {sorted(set(hist['learning rate']), reverse=True)}")

# ------------------------------------------------------------------ task 20: save, reload, assert
os.makedirs("models", exist_ok=True)
torch.save(best_state, "models/cancel_mlp.pt")
fresh = CancelMLP(n_features)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.load_state_dict(best_state)
diff = float(np.max(np.abs(predict_logits(fresh, Xv_t) - predict_logits(model, Xv_t))))
assert diff < 1e-6
print(f"Checkpoint reload: max |logit difference| on validation set = {diff:.2e} (< 1e-6)")
size_kb = os.path.getsize("models/cancel_mlp.pt") / 1e3

# ------------------------------------------------------------------ task 21: comparison on the test set
def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


# NN threshold: same cost rule, chosen on the validation part of the training set (never on test)
p_val = sigmoid(predict_logits(fresh, Xv_t))
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_costs = np.array([cost_per_1000(y_val, (p_val >= t).astype(int)) for t in grid])
nn_th = float(grid[int(np.argmin(val_costs))])
with open("models/cancel_threshold.json") as f:
    xgb_th = json.load(f)["threshold"]

p_nn = sigmoid(predict_logits(fresh, torch.from_numpy(X_te)))
p_xgb = cancel_pipe.predict_proba(test)[:, 1]
rows = []
for name, p, th in (("Stage 2 model (XGBoost)", p_xgb, xgb_th), ("PyTorch MLP", p_nn, nn_th)):
    pred = (p >= th).astype(int)
    rows.append({"model": name, "threshold (cost rule)": th, "PR-AUC": average_precision_score(y_te, p),
                 "recall": recall_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
                 "cost INR / 1,000 orders": cost_per_1000(y_te, pred)})
cmp_df = pd.DataFrame(rows)
print(cmp_df.to_string(index=False))
x, m = rows[0], rows[1]

better_cost = m["cost INR / 1,000 orders"] < x["cost INR / 1,000 orders"] - 1e-9
cost_gap = abs(m["cost INR / 1,000 orders"] - x["cost INR / 1,000 orders"])
if better_cost and cost_gap > 0.03 * x["cost INR / 1,000 orders"]:
    reco = (f"Serve the neural network only if the extra moving parts are acceptable: it lowers the test cost by INR {cost_gap:.0f} per 1,000 orders "
            f"({m['cost INR / 1,000 orders']:.0f} vs {x['cost INR / 1,000 orders']:.0f}) and has PR-AUC {m['PR-AUC']:.3f} vs {x['PR-AUC']:.3f}. "
            "Its threshold was set on only a few hundred validation positives, so the gain is uncertain. The tree model keeps the clear SHAP explanations "
            "operations teams use. Because the margin is modest, I would keep XGBoost as the production model and shadow-test the network before switching.")
else:
    reco = (f"XGBoost is to be used. Its PR-AUC is {x['PR-AUC']:.3f} compared with {m['PR-AUC']:.3f} for the neural network. "
            "Though the neural network catches more cancellations, it raises more false alarms. "
            "SHAP gives a per-order explanation for XGBoost, but no equivalent built-in exists for the neural network. "
            "From an operating-cost perspective, the network adds a second model to retrain, monitor and keep compatible with the preprocessing, "
            "and it gives no accuracy gain in return; its threshold was also set on a small validation set. "
            "(Torch is already in the serving image for the support assistant, so image size is not the difference.)")
assert len(reco.split()) <= 150, len(reco.split())

_lr0 = float(hist["learning rate"].iloc[0])
_cut = hist.index[hist["learning rate"] < _lr0 - 1e-12]
_cut_epoch = int(hist.loc[_cut[0], "epoch"]) if len(_cut) else None
epoch_comment = (f"Training loss keeps falling to the last epoch ({hist['train loss'].iloc[0]:.2f} to {hist['train loss'].iloc[-1]:.2f}) while validation "
                 f"PR-AUC peaks at epoch {best_epoch} and then drifts down, the usual sign that the network starts to memorise the training orders. "
                 + (f"The scheduler first halved the rate at epoch {_cut_epoch}, after that peak, so here it did not improve the best result; "
                    "early stopping did the real work." if _cut_epoch and _cut_epoch > best_epoch else
                    "The scheduler's halving of the rate did not lift the validation score further; early stopping did the real work."))
cmp_comment = (f"The network flags more of the real cancellations (recall {m['recall']:.2f} against {x['recall']:.2f}) but at lower precision "
               f"({m['precision']:.2f} against {x['precision']:.2f}), so it triggers more unnecessary confirmation calls. Its PR-AUC ({m['PR-AUC']:.3f} against "
               f"{x['PR-AUC']:.3f}) does not depend on any threshold, so the gap in ranking quality cannot be blamed on where the cut-off was set; the threshold "
               f"only affects the cost column. The network's best validation PR-AUC ({best_ap:.3f}) is also higher than its test figure, which is expected because that "
               "validation set was used to pick the epoch. With about 9,500 training orders and 35 tabular features, a tree ensemble is often as good as or better than a "
               "small network, and this comparison is consistent with that.")

rep.add("# Part B, Stage 3 - Neural-network challenger (PyTorch)", "",
        "All numbers come from `scripts/partB_neural.py`. The network uses the same training/test files and the same fitted preprocessing as Stage 2 "
        "(`models/cancel_pipeline.joblib`, all steps but the model, as dense arrays); the standardisation statistics were fitted on the whole training set without labels. "
        f"A stratified 20% part of the training set (seed 42; {len(idx_val)} rows, {int(y_val.sum())} positives) is held out for early stopping, the scheduler and the threshold.", "",
        "## 1. Architecture and parameter count", "",
        f"`CancelMLP(nn.Module)`: input ({n_features} preprocessed features) -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit). "
        "Batch normalisation comes before the activation on both hidden layers; the output layer has neither batch normalisation nor a ReLU. "
        "All linear layers use He (Kaiming normal) initialisation with zero biases.", "",
        md_table(pd.DataFrame([
            ["linear layers: " + " + ".join(f"({a}x{b}+{b})" for a, b in zip(dims[:-1], dims[1:])), linear_params],
            ["batch-norm scale and shift: 2x64 + 2x32", bn_params],
            ["total by formula", formula_count],
            ["sum(p.numel() for p in model.parameters())", torch_count],
            ["equal (asserted)", "yes"],
        ], columns=["part", "parameters"])), "",
        "## 2. Training setup", "",
        f"Loss: `BCEWithLogitsLoss` (sigmoid output + binary cross-entropy in one numerically stable op) with `pos_weight` = {float(pos_weight):.2f} "
        "(negatives / positives of the fitting rows) to counter the imbalance. Optimiser: Adam (lr 1e-3, weight decay 1e-5). "
        "Mini-batches of 256 from a shuffling `DataLoader`; each batch runs: zero the gradients, forward pass, loss, backward pass, optimiser step. "
        "Evaluation runs in `eval()` mode under `torch.no_grad()`. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). "
        f"Early stopping on validation PR-AUC with patience {PATIENCE}, cap {MAX_EPOCHS} epochs.", "",
        "## 3. Epoch table", "",
        md_table(hist, floatfmt="{:.6g}"), "",
        (f"Early stopping triggered at epoch {stopped_at}; the best epoch was {best_epoch} (validation PR-AUC {best_ap:.4f}) and its weights were kept. "
         if stopped_at else f"The {MAX_EPOCHS}-epoch cap was reached; the best epoch was {best_epoch} (validation PR-AUC {best_ap:.4f}). ") +
        "The learning-rate column shows the scheduler halving the rate after the validation metric stopped improving.", "",
        epoch_comment, "",
        "## 4. Checkpoint", "",
        f"`torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` ({size_kb:.1f} kB). It was reloaded into a freshly constructed `CancelMLP`; "
        f"the maximum absolute difference of the validation logits is {diff:.2e}, below 1e-6 (asserted).", "",
        "## 5. Comparison on the test set", "",
        f"Both models use the Stage 2 threshold rule (lowest cost with FN = INR 120 and FP = INR 15 over thresholds 0.05 to 0.95): XGBoost uses the saved threshold "
        f"{xgb_th:.2f} (training out-of-fold); the network uses {nn_th:.2f}, chosen on the validation part of the training set. Same {len(y_te)} test orders for both.", "",
        md_table(cmp_df), "",
        cmp_comment, "",
        "## 6. Recommendation", "", reco, "")
rep.write("reports/partB_neural_challenger.md")
print(f"Recommendation ({len(reco.split())} words): {reco}")
print("Wrote reports/partB_neural_challenger.md and models/cancel_mlp.pt")
