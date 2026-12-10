from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Gleiches Tag-Schema wie in den anderen Skripten
LOOKBACK = 168
HORIZON = 24
BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
HIDDEN_SIZE = 96
NUM_LAYERS = 2
DROPOUT = 0.2
SEED = 42

TRUNCATE_COVID_PERIOD = True
SPIKE_Z_THRESH = 5.0
CLEAN_DIFF_SPIKES = True


def build_run_tag() -> str:
    covid_tag = "nocovid" if TRUNCATE_COVID_PERIOD else "fullperiod"
    spike_tag = f"despike{SPIKE_Z_THRESH:g}" if CLEAN_DIFF_SPIKES else "rawspikes"
    lr_tag = f"{LR:.0e}".replace("+", "")
    return (
        f"lb{LOOKBACK}_h{HORIZON}_"
        f"hs{HIDDEN_SIZE}_nl{NUM_LAYERS}_do{DROPOUT:g}_"
        f"ep{EPOCHS}_lr{lr_tag}_bs{BATCH_SIZE}_s{SEED}_"
        f"{covid_tag}_{spike_tag}"
    )


def plot_convergence(artifact_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    histories: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for arch in ("rnn", "gru", "lstm"):
        ckpt_path = artifact_dir / f"{arch}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "val_losses" in ckpt and len(ckpt["val_losses"]) > 0:
            tr = np.asarray(ckpt.get("train_losses", []), dtype=np.float64)
            va = np.asarray(ckpt["val_losses"], dtype=np.float64)
            histories[arch.upper()] = (tr, va)

    if not histories:
        raise FileNotFoundError(
            f"Keine Epochen-Historien in {artifact_dir} gefunden. "
            "Bitte train_losses/val_losses beim Speichern der .pt-Checkpoints mitschreiben."
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    # 1. Validation-Loss (MSE) über Epochen -> zeigt Konvergenzgeschwindigkeit & Best-Epoche
    for name, (_, va) in histories.items():
        epochs = np.arange(1, len(va) + 1)
        best_idx = int(np.argmin(va))
        line, = axes[0].plot(epochs, va, marker="o", markersize=3.5, linewidth=1.8, label=name)
        axes[0].scatter(
            [epochs[best_idx]],
            [va[best_idx]],
            color=line.get_color(),
            s=55,
            zorder=5,
        )

    axes[0].set_title("Validation-Loss (MSE) pro Epoche")
    axes[0].set_xlabel("Epoche")
    axes[0].set_ylabel("Val MSE (skaliert)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Train-Loss (MSE) über Epochen
    for name, (tr, _) in histories.items():
        if tr.size == 0:
            continue
        epochs = np.arange(1, len(tr) + 1)
        axes[1].plot(epochs, tr, marker="o", markersize=3.5, linewidth=1.8, label=name)

    axes[1].set_title("Train-Loss (MSE) pro Epoche")
    axes[1].set_xlabel("Epoche")
    axes[1].set_ylabel("Train MSE (skaliert)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Konvergenzverlauf von RNN, GRU und LSTM", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "05_convergence_epochs.png", dpi=160)
    plt.close(fig)

    for name, (tr, va) in histories.items():
        best_ep = int(np.argmin(va)) + 1
        print(
            f"{name:4s} | bester Val-Loss bei Epoche {best_ep:2d}/{len(va):2d} "
            f"(val_mse={np.min(va):.5f}, final_train_mse={tr[-1] if tr.size else np.nan:.5f})"
        )


def main() -> None:
    run_tag = build_run_tag()
    artifact_dir = Path(f"artifacts_{run_tag}")
    plot_dir = Path(f"plots_val_{run_tag}")
    plot_convergence(artifact_dir, plot_dir)
    print(f"Konvergenz-Plot gespeichert in: {plot_dir.resolve()}")


if __name__ == "__main__":
    main()
