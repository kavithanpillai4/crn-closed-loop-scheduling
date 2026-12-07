# =============================================================================
# KAGGLE: train the CNN/LSTM pipeline and build the observation-level bank
# One notebook cell. Needs: Accelerator = GPU, dataset added as Input.
# Outputs (in /kaggle/working): obs_bank.npz, checkpoint_seed1234.pt,
#                               conf_outputs/seed1234/*.npy
# =============================================================================
"""
===============================================================================
Paper 3 — Perception Pipeline Training (CNN + LSTM + Temperature Scaling)
===============================================================================
Run this in Google Colab. Structure: paste each "# %% [cell N]" block into its
own Colab cell (or just run the whole file as-is with `!python train_....py`).

Designed to run FAST:
  - Runtime > Change runtime type > GPU (T4 is fine)
  - Data loaded fully into RAM once (no per-batch disk I/O)
  - Mixed precision (torch.cuda.amp) for the CNN branch
  - Large batch size (256) since ResNet-50 on 128x128 1-channel is cheap
  - LSTM branch trains in seconds (tiny model, tiny sequences)

Expected wall-clock on a T4: ~1-3 min for CNN (30 epochs), ~10-20s for LSTM.

*** DATASET: unchanged, original tail-64 convention ***
Per project decision, PerceptionDataset is kept exactly as originally
generated/uploaded (CRN_Synthetic_Dataset_v1.zip), so it stays consistent
with Papers 1 and 2 and with Section IV-A of the current draft ("raw complex
I/Q sequence of length 64"). `regen_dataset_full_iq.py` (full 512-sample I/Q)
exists but is NOT used by default -- it's kept on disk only in case you
revisit this decision later.

*** KNOWN LIMITATION: LSTM branch has weak discrimination on this window ***
Diagnosed empirically against the actual dataset: the burst carrying
detection information is placed at a uniformly random start position across
the 512-sample raw signal, so the last-64-sample tail window the LSTM sees
only overlaps the burst ~15-20% of the time (measured corr(energy,label) =
0.058; best single-threshold accuracy from that window alone = 0.591, versus
a 0.587 majority-class baseline). This means the LSTM branch's contribution
to the fused confidence score is expected to remain close to non-discriminative
(AUC near 0.5) under the retained dataset convention -- this is a property of
the fixed window, not a training bug, and no amount of retraining fixes it.
This should be stated explicitly as a limitation in the paper (Section IV-A
or the results discussion of the fused pipeline) rather than presented as a
fully-functioning second modality. The CNN branch remains the primary source
of discriminative signal; fusion weights (w_c, w_l) may be worth revisiting
given this asymmetry -- see the note after Table III below.

*** FIX: CNN branch now checkpoints on best val_loss ***
The first run trained past its useful point: train_loss fell from 0.63->0.07
while val_loss ROSE from 0.55->1.93 (val_acc dropped from 0.71 to 0.62) --
classic overfitting, and the saved model was the epoch-30 (worst) checkpoint.
Fix: `train_branch` now tracks val_loss every epoch, keeps the best-performing
state_dict in memory, and restores it before returning. Also added a small
weight_decay (CNN only) to slow the memorization. Training still runs all 30
epochs (per Section V-C) but the checkpoint you get out is the best one, not
the last one.

Matches Paper 3 Section IV/V:
  - CNN branch: ResNet-50 backbone, 1-channel adapted conv1, input = 128x128
    magnitude spectrogram (STFT, FFT=256, win=128, hop=32)
  - LSTM branch: two-layer LSTM w/ dropout, input = 64-sample complex I/Q
    (real/imag as 2 channels) -- unchanged, see limitation note above
  - Both trained independently, BCE loss, Adam lr=1e-3, 30 epochs
  - Post-hoc temperature scaling per Eq. (9): kappa = sigmoid((wc*zCNN + wl*zLSTM)/T)
  - Metrics: ECE, NLL, Brier, AUC -> Table III format
===============================================================================
"""

# %% [cell 1] -----------------------------------------------------------------
# SETUP: install/import, GPU check
# ------------------------------------------------------------------------------
import os, sys, time, json, zipfile, io
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchvision.models import resnet50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type != "cuda":
    raise RuntimeError("No GPU. In Kaggle: Settings (right panel) -> Accelerator -> GPU T4 x2 or P100, "
                       "then run again. On CPU this script takes many hours.")

torch.backends.cudnn.benchmark = True  # fixed input sizes -> faster convs

SEED = int(os.environ.get("SEED", "1234"))   # three runs: SEED=1234, 1235, 1236
torch.manual_seed(SEED)
np.random.seed(SEED)

# %% [cell 2] -----------------------------------------------------------------
# LOAD DATASET (Kaggle): finds y_train.npy anywhere under /kaggle/input,
# also inside a zip that Kaggle did not extract
# ------------------------------------------------------------------------------
import glob
def find_data_dir():
    for root in ("/kaggle/input", "/kaggle/working", "."):
        hits = glob.glob(os.path.join(root, "**", "y_train.npy"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    return None

DATA_DIR = find_data_dir()
if DATA_DIR is None:
    zips = glob.glob("/kaggle/input/**/*.zip", recursive=True)
    if not zips:
        raise FileNotFoundError("Dataset not found. In the notebook: + Add Input -> Datasets -> "
                                "your PerceptionDataset upload (or upload the zip as a new dataset).")
    print("Extracting", zips[0])
    with zipfile.ZipFile(zips[0], "r") as zf:
        zf.extractall("/kaggle/working/PerceptionDataset")
    DATA_DIR = find_data_dir()
print("Using dataset folder:", DATA_DIR)

def load_split(name):
    X_spec = np.load(os.path.join(DATA_DIR, f"X_spec_{name}.npy"))  # (N,128,128) float32 [0,1]
    X_iq   = np.load(os.path.join(DATA_DIR, f"X_iq_{name}.npy"))    # (N,64,2)   float32
    y      = np.load(os.path.join(DATA_DIR, f"y_{name}.npy"))       # (N,)       int64
    return X_spec, X_iq, y

print("Loading train/val/test ...")
Xs_tr, Xi_tr, y_tr = load_split("train")
Xs_va, Xi_va, y_va = load_split("val")
Xs_te, Xi_te, y_te = load_split("test")
print("Shapes:", Xs_tr.shape, Xi_tr.shape, y_tr.shape,
      "|", Xs_va.shape, Xi_va.shape, y_va.shape,
      "|", Xs_te.shape, Xi_te.shape, y_te.shape)

# %% [cell 3] -----------------------------------------------------------------
# TENSORS + DATALOADERS (all in RAM/VRAM-friendly, no per-batch disk I/O)
# ------------------------------------------------------------------------------
def to_spec_tensor(X):
    # (N,128,128) -> (N,1,128,128) float32
    return torch.from_numpy(X).float().unsqueeze(1)

def to_iq_tensor(X):
    # (N,64,2) float32, kept as-is for LSTM (batch, seq_len, features)
    return torch.from_numpy(X).float()

def to_label_tensor(y):
    return torch.from_numpy(y).float()

spec_tr_t, spec_va_t, spec_te_t = to_spec_tensor(Xs_tr), to_spec_tensor(Xs_va), to_spec_tensor(Xs_te)
iq_tr_t,   iq_va_t,   iq_te_t   = to_iq_tensor(Xi_tr),   to_iq_tensor(Xi_va),   to_iq_tensor(Xi_te)
y_tr_t,    y_va_t,    y_te_t    = to_label_tensor(y_tr), to_label_tensor(y_va), to_label_tensor(y_te)

BATCH_SIZE = 256
NUM_WORKERS = 0  # data are already in RAM; worker processes only add overhead

spec_train_loader = DataLoader(TensorDataset(spec_tr_t, y_tr_t), batch_size=BATCH_SIZE,
                                shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
spec_val_loader   = DataLoader(TensorDataset(spec_va_t, y_va_t), batch_size=512,
                                shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
spec_test_loader  = DataLoader(TensorDataset(spec_te_t, y_te_t), batch_size=512,
                                shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

iq_train_loader = DataLoader(TensorDataset(iq_tr_t, y_tr_t), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)
iq_val_loader   = DataLoader(TensorDataset(iq_va_t, y_va_t), batch_size=512,
                              shuffle=False, num_workers=0, pin_memory=True)
iq_test_loader  = DataLoader(TensorDataset(iq_te_t, y_te_t), batch_size=512,
                              shuffle=False, num_workers=0, pin_memory=True)

# %% [cell 4] -----------------------------------------------------------------
# MODELS: ResNet-50 (1-channel adapted) for CNN branch, 2-layer LSTM branch
# ------------------------------------------------------------------------------
class CNNBranch(nn.Module):
    """ResNet-50 backbone adapted for 1-channel 128x128 spectrogram input."""
    def __init__(self):
        super().__init__()
        # weights=None: synthetic 1-channel radar spectrograms have no
        # meaningful overlap with ImageNet statistics, and training from
        # scratch on 20k samples for 30 epochs is fast and sufficient here.
        backbone = resnet50(weights=None)
        old_conv1 = backbone.conv1
        backbone.conv1 = nn.Conv2d(1, old_conv1.out_channels, kernel_size=7,
                                    stride=2, padding=3, bias=False)
        backbone.fc = nn.Linear(backbone.fc.in_features, 1)  # single logit
        self.net = backbone

    def forward(self, x):
        return self.net(x).squeeze(-1)  # (batch,) logit


class LSTMBranch(nn.Module):
    """Two-layer LSTM with dropout over the 64-sample complex I/Q tail window
    (real/imag as 2 channels) -- unchanged from the original dataset.
    NOTE: this window has weak discriminative signal for this synthetic
    dataset (see module docstring, 'KNOWN LIMITATION'); this branch is
    expected to perform close to a majority-class predictor. Retained as-is
    for consistency with Papers 1/2 and the current draft's Section IV-A."""
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                             num_layers=num_layers, batch_first=True,
                             dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, 64, 2)
        out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_size), final layer's last step
        return self.fc(last_hidden).squeeze(-1)  # (batch,) logit


# %% [cell 5] -----------------------------------------------------------------
# TRAIN LOOP (shared helper) with AMP for speed
# ------------------------------------------------------------------------------
def train_branch(model, train_loader, val_loader, epochs=30, lr=1e-3, name="branch",
                  weight_decay=1e-4):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss, n_seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * xb.size(0)
            n_seen += xb.size(0)

        train_loss = running_loss / n_seen

        model.eval()
        val_loss, val_seen, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                val_seen += xb.size(0)
                correct += ((torch.sigmoid(logits) > 0.5).float() == yb).sum().item()

        val_loss /= val_seen
        val_acc = correct / val_seen
        dt = time.time() - t0

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        marker = "  <- best so far" if is_best else ""
        print(f"[{name}] epoch {epoch:2d}/{epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  ({dt:.1f}s){marker}")

    print(f"[{name}] restoring best checkpoint from epoch {best_epoch} "
          f"(val_loss={best_val_loss:.4f})")
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def get_logits(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            logits = model(xb)
        all_logits.append(logits.float().cpu())
        all_labels.append(yb)
    return torch.cat(all_logits), torch.cat(all_labels)


# %% [cell 6] -----------------------------------------------------------------
# TRAIN BOTH BRANCHES INDEPENDENTLY
# ------------------------------------------------------------------------------
EPOCHS = 30
LR = 1e-3

print("\n=== Training CNN branch (ResNet-50, 1-channel, spectrograms) ===")
cnn_model = CNNBranch()
cnn_model = train_branch(cnn_model, spec_train_loader, spec_val_loader,
                          epochs=EPOCHS, lr=LR, name="CNN")

print("\n=== Training LSTM branch (2-layer LSTM, I/Q sequences) ===")
lstm_model = LSTMBranch()
lstm_model = train_branch(lstm_model, iq_train_loader, iq_val_loader,
                           epochs=EPOCHS, lr=LR, name="LSTM", weight_decay=0.0)

# %% [cell 7] -----------------------------------------------------------------
# COLLECT LOGITS ON VAL/TEST FOR FUSION + TEMPERATURE SCALING (Eq. 9)
# ------------------------------------------------------------------------------
z_cnn_val,  y_val_chk  = get_logits(cnn_model, spec_val_loader)
z_cnn_test, y_test_chk = get_logits(cnn_model, spec_test_loader)
z_lstm_val,  _ = get_logits(lstm_model, iq_val_loader)
z_lstm_test, _ = get_logits(lstm_model, iq_test_loader)

# sanity: label ordering must match across branches (same underlying samples)
assert torch.equal(y_val_chk, torch.from_numpy(y_va).float())
assert torch.equal(y_test_chk, torch.from_numpy(y_te).float())

y_val_t, y_test_t = y_val_chk, y_test_chk

# Fixed fusion weights (wc + wl = 1), Eq. (9)
W_C, W_L = 0.5, 0.5
z_fused_val  = W_C * z_cnn_val  + W_L * z_lstm_val
z_fused_test = W_C * z_cnn_test + W_L * z_lstm_test

# %% [cell 8] -----------------------------------------------------------------
# TEMPERATURE SCALING: fit single T on the fused logit via validation NLL
# ------------------------------------------------------------------------------
class TemperatureScaler(nn.Module):
    def __init__(self, init_T=1.0):
        super().__init__()
        self.log_T = nn.Parameter(torch.tensor(np.log(init_T), dtype=torch.float32))

    @property
    def T(self):
        return torch.exp(self.log_T)

    def forward(self, logits):
        return logits / self.T


def fit_temperature(logits, labels, max_iter=100):
    scaler = TemperatureScaler()
    optimizer = torch.optim.LBFGS(scaler.parameters(), lr=0.05, max_iter=max_iter)
    criterion = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaler.T.item()

T_fused = fit_temperature(z_fused_val, y_val_t)
print(f"\nFitted fusion temperature T = {T_fused:.4f}")

kappa_test = torch.sigmoid(z_fused_test / T_fused)          # calibrated fused confidence
kappa_val  = torch.sigmoid(z_fused_val  / T_fused)

# For reference/diagnostics: per-branch temperatures too (not used in Eq. 9,
# but useful to sanity-check against Paper 2's T_CNN=0.50 / T_LSTM=0.80)
T_cnn  = fit_temperature(z_cnn_val,  y_val_t)
T_lstm = fit_temperature(z_lstm_val, y_val_t)
print(f"(diagnostic) per-branch temperatures: T_CNN={T_cnn:.4f}  T_LSTM={T_lstm:.4f}")

kappa_cnn_test  = torch.sigmoid(z_cnn_test  / T_cnn)
kappa_lstm_test = torch.sigmoid(z_lstm_test / T_lstm)

# %% [cell 9] -----------------------------------------------------------------
# METRICS: ECE, NLL, Brier, AUC  -> Table III
# ------------------------------------------------------------------------------
def expected_calibration_error(probs, labels, n_bins=15):
    probs = probs.numpy()
    labels = labels.numpy()
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    N = len(probs)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum() / N) * abs(acc - conf)
    return ece

def nll(probs, labels, eps=1e-7):
    probs = probs.numpy().clip(eps, 1 - eps)
    labels = labels.numpy()
    return -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))

def brier(probs, labels):
    probs = probs.numpy()
    labels = labels.numpy()
    return np.mean((probs - labels) ** 2)

def auc_score(probs, labels):
    # rank-based AUC, no sklearn dependency needed
    probs = probs.numpy()
    labels = labels.numpy()
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1)
    sum_ranks_pos = ranks[labels == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auc

def report_row(name, probs, labels):
    return {
        "Model": name,
        "ECE": expected_calibration_error(probs, labels),
        "NLL": nll(probs, labels),
        "Brier": brier(probs, labels),
        "AUC": auc_score(probs, labels),
    }

# Uncalibrated raw sigmoid outputs (T=1) for comparison
raw_cnn_test   = torch.sigmoid(z_cnn_test)
raw_lstm_test  = torch.sigmoid(z_lstm_test)
raw_fused_test = torch.sigmoid(z_fused_test)

table_III = [
    report_row("CNN (raw, T=1)",        raw_cnn_test,   y_test_t),
    report_row("LSTM (raw, T=1)",       raw_lstm_test,  y_test_t),
    report_row("Fused (raw, T=1)",      raw_fused_test, y_test_t),
    report_row("CNN (calibrated)",      kappa_cnn_test,  y_test_t),
    report_row("LSTM (calibrated)",     kappa_lstm_test, y_test_t),
    report_row("Fused (calibrated)",    kappa_test,      y_test_t),
]

print("\n" + "=" * 70)
print("TABLE III — Calibration and Discrimination Metrics (test split)")
print("=" * 70)
header = f"{'Model':<22}{'ECE':>10}{'NLL':>10}{'Brier':>10}{'AUC':>10}"
print(header)
print("-" * len(header))
for row in table_III:
    print(f"{row['Model']:<22}{row['ECE']*100:>9.2f}%{row['NLL']:>10.4f}"
          f"{row['Brier']:>10.4f}{row['AUC']:>10.4f}")
print("=" * 70)
print(f"Fitted temperatures -> T_CNN={T_cnn:.4f}  T_LSTM={T_lstm:.4f}  T_fused={T_fused:.4f}")
print(f"Fusion weights -> w_c={W_C}  w_l={W_L}")

lstm_auc = report_row("LSTM (calibrated)", kappa_lstm_test, y_test_t)["AUC"]
if lstm_auc < 0.55:
    print("\nNOTE: LSTM branch AUC is near chance (0.5). This is the known,")
    print("expected limitation of the retained tail-64 I/Q window (see module")
    print("docstring) -- not a training failure. Document this explicitly in")
    print("the paper rather than treating the fused pipeline as two equally")
    print("contributing modalities.")

# %% [cell 10] ----------------------------------------------------------------
# SAVE EVERYTHING NEEDED FOR THE CLOSED-LOOP SCHEDULER (frozen pipeline)
# ------------------------------------------------------------------------------
os.makedirs("perception_pipeline_out", exist_ok=True)

torch.save(cnn_model.state_dict(),  "perception_pipeline_out/cnn_branch.pt")
torch.save(lstm_model.state_dict(), "perception_pipeline_out/lstm_branch.pt")

pipeline_config = {
    "w_c": W_C,
    "w_l": W_L,
    "T_cnn": T_cnn,
    "T_lstm": T_lstm,
    "T_fused": T_fused,
    "epochs": EPOCHS,
    "lr": LR,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "table_III": table_III,
}
with open("perception_pipeline_out/pipeline_config.json", "w") as f:
    json.dump(pipeline_config, f, indent=2, default=float)

print("\nSaved: perception_pipeline_out/cnn_branch.pt")
print("Saved: perception_pipeline_out/lstm_branch.pt")
print("Saved: perception_pipeline_out/pipeline_config.json")
print("\nThese are the FROZEN pipeline artifacts to feed into the closed-loop")
print("scheduler (Section IV-D / V-D): load the two state_dicts, compute")
print("kappa_n,m(t) = sigmoid((w_c*z_CNN + w_l*z_LSTM) / T_fused) per node,")
print("and never update these weights during the scheduling simulation.")

# %% [cell 11] ----------------------------------------------------------------
# SAVE THE HELD-OUT OUTPUTS USED BY THE SCHEDULER (conf_outputs/)
# ------------------------------------------------------------------------------
out = os.path.join("/kaggle/working", "conf_outputs", f"seed{SEED}")
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, "kappa_test.npy"),      kappa_test.cpu().numpy())       # fused, calibrated
np.save(os.path.join(out, "kappa_cnn_test.npy"),  kappa_cnn_test.cpu().numpy())   # CNN only, calibrated
np.save(os.path.join(out, "kappa_lstm_test.npy"), kappa_lstm_test.cpu().numpy())  # LSTM only, calibrated
np.save(os.path.join(out, "y_test.npy"),          y_test_t.cpu().numpy())
print("Saved held-out outputs to", out)



# %% [cell 12] ----------------------------------------------------------------
# OBSERVATION-LEVEL CONFIDENCE BANK  (review, Reviewer 2 Comment 2)
#
# Run in the SAME Colab session, right after train_perception.py has finished
# (it needs cnn_model, lstm_model, W_C, W_L, T_fused, T_cnn, T_lstm, device).
#
# For every SNR on a 0.5 dB grid from 0 to 14 dB, it generates fresh I/Q
# records with the SAME generator as the PerceptionDataset [40] (1-3 tones,
# random Hann burst of 64-160 samples, unit-variance complex noise), builds
# the same 128x128 spectrogram and 64-sample I/Q tail, and runs the trained,
# temperature-scaled pipeline on them. Nothing here depends on a label: the
# classifier only sees the observation, exactly as it would inside the loop.
# SNRs above 10 dB lie outside the training range and show how the classifier
# behaves when the closed loop raises a node's SNR (covariate shift).
# ------------------------------------------------------------------------------
import numpy as np
import torch

IQ_LEN_RAW, IQ_LEN_LSTM = 512, 64
SNR_GRID = np.round(np.arange(0.0, 14.0 + 1e-9, 0.5), 2)
N_PER_SNR = 2000
BANK_SEED = 777


def make_raw_iq_at_snr(snr_db, rng):
    """Identical signal model to DATASET CODE make_raw_iq_and_label(),
    with the SNR given instead of drawn."""
    N = IQ_LEN_RAW
    t = np.arange(N)
    burst_len = rng.integers(64, 161)
    start = rng.integers(0, N - burst_len + 1)
    window = np.zeros(N, dtype=np.float32)
    window[start:start + burst_len] = np.hanning(burst_len).astype(np.float32)
    sig = np.zeros(N, dtype=np.complex64)
    num_tones = rng.integers(1, 4)
    noise_sigma = np.sqrt(1.0 / 2.0)
    base_amp = np.sqrt(2.0 * 10.0 ** (snr_db / 10.0)) / max(num_tones, 1)
    for _ in range(num_tones):
        f = rng.uniform(0.01, 0.25)
        phase = rng.uniform(0, 2 * np.pi)
        amp = base_amp * rng.uniform(0.5, 1.5)
        sig += amp * np.exp(1j * (2 * np.pi * f * t + phase)) * window
    noise = rng.normal(0, noise_sigma, N) + 1j * rng.normal(0, noise_sigma, N)
    return (sig + noise).astype(np.complex64)


def make_spectrogram(iq, spec_shape=(128, 128)):
    """Identical to DATASET CODE make_spectrogram()."""
    win_len, hop, nfft = 128, 32, 256
    window = np.hanning(win_len).astype(np.float32)
    frames = [np.abs(np.fft.fft(iq[s:s + win_len] * window, n=nfft)[: nfft // 2 + 1]).astype(np.float32)
              for s in range(0, len(iq) - win_len + 1, hop)]
    spec = np.stack(frames, axis=1)
    out = np.zeros(spec_shape, dtype=np.float32)
    h, w = min(spec_shape[0], spec.shape[0]), min(spec_shape[1], spec.shape[1])
    out[:h, :w] = spec[:h, :w]
    out -= out.min()
    if out.max() > 0:
        out /= out.max()
    return out


@torch.no_grad()
def logits_of(model, x, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        out.append(model(torch.from_numpy(x[i:i + bs]).to(device)).float().cpu())
    return torch.cat(out)


rng = np.random.default_rng(BANK_SEED)
K_fused = np.zeros((len(SNR_GRID), N_PER_SNR), np.float32)
K_cnn = np.zeros_like(K_fused)
K_lstm = np.zeros_like(K_fused)
for b, snr_db in enumerate(SNR_GRID):
    spec = np.zeros((N_PER_SNR, 1, 128, 128), np.float32)
    iqt = np.zeros((N_PER_SNR, IQ_LEN_LSTM, 2), np.float32)
    for i in range(N_PER_SNR):
        iq = make_raw_iq_at_snr(snr_db, rng)
        spec[i, 0] = make_spectrogram(iq)
        iqt[i, :, 0], iqt[i, :, 1] = iq[-IQ_LEN_LSTM:].real, iq[-IQ_LEN_LSTM:].imag
    # spec has shape (N,1,128,128), the same as to_spec_tensor() in training
    z_c = logits_of(cnn_model, spec)
    z_l = logits_of(lstm_model, iqt)
    K_fused[b] = torch.sigmoid((W_C * z_c + W_L * z_l) / T_fused).numpy()
    K_cnn[b] = torch.sigmoid(z_c / T_cnn).numpy()
    K_lstm[b] = torch.sigmoid(z_l / T_lstm).numpy()
    print(f"SNR {snr_db:5.1f} dB  mean kappa = {K_fused[b].mean():.3f}")

np.savez_compressed("/kaggle/working/obs_bank.npz", snr_grid=SNR_GRID, kappa_fused=K_fused,
                    kappa_cnn=K_cnn, kappa_lstm=K_lstm,
                    T_fused=float(T_fused), T_cnn=float(T_cnn), T_lstm=float(T_lstm),
                    seed=BANK_SEED)
torch.save({"cnn": cnn_model.state_dict(), "lstm": lstm_model.state_dict(),
            "T_fused": float(T_fused), "T_cnn": float(T_cnn), "T_lstm": float(T_lstm),
            "w_c": W_C, "w_l": W_L}, f"/kaggle/working/checkpoint_seed{SEED}.pt")
print("Saved /kaggle/working/obs_bank.npz and", f"/kaggle/working/checkpoint_seed{SEED}.pt")

print("Done. Download obs_bank.npz, checkpoint_seed*.pt and conf_outputs/ from the Output panel (right side).")
