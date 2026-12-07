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

np.savez_compressed("obs_bank.npz", snr_grid=SNR_GRID, kappa_fused=K_fused,
                    kappa_cnn=K_cnn, kappa_lstm=K_lstm,
                    T_fused=float(T_fused), T_cnn=float(T_cnn), T_lstm=float(T_lstm),
                    seed=BANK_SEED)
torch.save({"cnn": cnn_model.state_dict(), "lstm": lstm_model.state_dict(),
            "T_fused": float(T_fused), "T_cnn": float(T_cnn), "T_lstm": float(T_lstm),
            "w_c": W_C, "w_l": W_L}, f"checkpoint_seed{SEED}.pt")
print("Saved obs_bank.npz and", f"checkpoint_seed{SEED}.pt")

from google.colab import files   # download both files
files.download("obs_bank.npz")
files.download(f"checkpoint_seed{SEED}.pt")
