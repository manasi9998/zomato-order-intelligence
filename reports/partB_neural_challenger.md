# Part B, Stage 3 - Neural-network challenger (PyTorch)

All numbers come from `scripts/partB_neural.py`. The network uses the same training/test files and the same fitted preprocessing as Stage 2 (`models/cancel_pipeline.joblib`, all steps but the model, as dense arrays); the standardisation statistics were fitted on the whole training set without labels. A stratified 20% part of the training set (seed 42; 1914 rows, 125 positives) is held out for early stopping, the scheduler and the threshold.

## 1. Architecture and parameter count

`CancelMLP(nn.Module)`: input (35 preprocessed features) -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit). Batch normalisation comes before the activation on both hidden layers; the output layer has neither batch normalisation nor a ReLU. All linear layers use He (Kaiming normal) initialisation with zero biases.

| part | parameters |
|---|---|
| linear layers: (35x64+64) + (64x32+32) + (32x1+1) | 4417 |
| batch-norm scale and shift: 2x64 + 2x32 | 192 |
| total by formula | 4609 |
| sum(p.numel() for p in model.parameters()) | 4609 |
| equal (asserted) | yes |

## 2. Training setup

Loss: `BCEWithLogitsLoss` (sigmoid output + binary cross-entropy in one numerically stable op) with `pos_weight` = 14.28 (negatives / positives of the fitting rows) to counter the imbalance. Optimiser: Adam (lr 1e-3, weight decay 1e-5). Mini-batches of 256 from a shuffling `DataLoader`; each batch runs: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs in `eval()` mode under `torch.no_grad()`. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8, cap 60 epochs.

## 3. Epoch table

| epoch | train loss | val PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.30678 | 0.151516 | 0.001 |
| 2 | 1.17108 | 0.209482 | 0.001 |
| 3 | 1.10952 | 0.236961 | 0.001 |
| 4 | 1.06952 | 0.25392 | 0.001 |
| 5 | 1.03553 | 0.268554 | 0.001 |
| 6 | 1.01187 | 0.284615 | 0.001 |
| 7 | 0.989179 | 0.287038 | 0.001 |
| 8 | 0.968285 | 0.284807 | 0.001 |
| 9 | 0.950163 | 0.282665 | 0.001 |
| 10 | 0.932426 | 0.289696 | 0.001 |
| 11 | 0.924931 | 0.290137 | 0.001 |
| 12 | 0.903767 | 0.283932 | 0.001 |
| 13 | 0.886004 | 0.282961 | 0.001 |
| 14 | 0.873562 | 0.276702 | 0.001 |
| 15 | 0.853948 | 0.277916 | 0.001 |
| 16 | 0.835555 | 0.278786 | 0.0005 |
| 17 | 0.828762 | 0.277735 | 0.0005 |
| 18 | 0.818408 | 0.274476 | 0.0005 |
| 19 | 0.812537 | 0.273742 | 0.0005 |

Early stopping triggered at epoch 19; the best epoch was 11 (validation PR-AUC 0.2901) and its weights were kept. The learning-rate column shows the scheduler halving the rate after the validation metric stopped improving.

Training loss keeps falling to the last epoch (1.31 to 0.81) while validation PR-AUC peaks at epoch 11 and then drifts down, the usual sign that the network starts to memorise the training orders. The scheduler first halved the rate at epoch 16, after that peak, so here it did not improve the best result; early stopping did the real work.

## 4. Checkpoint

`torch.save(model.state_dict(), "models/cancel_mlp.pt")` (24.9 kB). It was reloaded into a freshly constructed `CancelMLP`; the maximum absolute difference of the validation logits is 0.00e+00, below 1e-6 (asserted).

## 5. Comparison on the test set

Both models use the Stage 2 threshold rule (lowest cost with FN = INR 120 and FP = INR 15 over thresholds 0.05 to 0.95): XGBoost uses the saved threshold 0.63 (training out-of-fold); the network uses 0.55, chosen on the validation part of the training set. Same 2392 test orders for both.

| model | threshold (cost rule) | PR-AUC | recall | precision | cost INR / 1,000 orders |
|---|---|---|---|---|---|
| Stage 2 model (XGBoost) | 0.6300 | 0.3289 | 0.5414 | 0.2478 | 5229.9331 |
| PyTorch MLP | 0.5500 | 0.2709 | 0.6242 | 0.1805 | 5750.4181 |

The network flags more of the real cancellations (recall 0.62 against 0.54) but at lower precision (0.18 against 0.25), so it triggers more unnecessary confirmation calls. Its PR-AUC (0.271 against 0.329) does not depend on any threshold, so the gap in ranking quality cannot be blamed on where the cut-off was set; the threshold only affects the cost column. The network's best validation PR-AUC (0.290) is also higher than its test figure, which is expected because that validation set was used to pick the epoch. With about 9,500 training orders and 35 tabular features, a tree ensemble is often as good as or better than a small network, and this comparison is consistent with that.

## 6. Recommendation

XGBoost is to be used. Its PR-AUC is 0.329 compared with 0.271 for the neural network. Though the neural network catches more cancellations, it raises more false alarms. SHAP gives a per-order explanation for XGBoost, but no equivalent built-in exists for the neural network. From an operating-cost perspective, the network adds a second model to retrain, monitor and keep compatible with the preprocessing, and it gives no accuracy gain in return; its threshold was also set on a small validation set. (Torch is already in the serving image for the support assistant, so image size is not the difference.)

