from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# 1. Konfiguration (muss zum jeweiligen Trainings-/Evaluationslauf passen)
# ==============================================================================
SPLIT = "test"  # "test" für finale Testdaten oder "val" für Validierungsdaten

# Dieselben Hyperparameter wie im Trainings-/Evaluationsskript, damit der
# codierte Ordnername (run_tag) exakt übereinstimmt
LOOKBACK = 168
HORIZON = 24
BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
HIDDEN_SIZE = 96
NUM_LAYERS = 2
DROPOUT = 0.2
SEED = 42

# Dieselben EDA-Vorverarbeitungsflags wie in load_and_prepare()
TRUNCATE_COVID_PERIOD = True
CUTOFF_DATE = "2020-01-07"
CLEAN_DIFF_SPIKES = True
SPIKE_Z_THRESH = 5.0


def build_run_tag() -> str:
    """Baut exakt dasselbe Hyperparameter-Tag wie das Hauptskript auf."""
    covid_tag = "nocovid" if TRUNCATE_COVID_PERIOD else "fullperiod"
    spike_tag = f"despike{SPIKE_Z_THRESH:g}" if CLEAN_DIFF_SPIKES else "rawspikes"
    lr_tag = f"{LR:.0e}".replace("+", "")
    return (
        f"lb{LOOKBACK}_h{HORIZON}_"
        f"hs{HIDDEN_SIZE}_nl{NUM_LAYERS}_do{DROPOUT:g}_"
        f"ep{EPOCHS}_lr{lr_tag}_bs{BATCH_SIZE}_s{SEED}_"
        f"{covid_tag}_{spike_tag}"
    )


# ==============================================================================
# 2. Laden der gespeicherten Prognosen, Metadaten und Zusammenfassungen
# ==============================================================================
def load_saved_data(
    artifact_dir: Path,
    eval_dir: Path,
    split: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame | None]:
    """
    Lädt Ground Truth (y_true) und Modellprognosen aus <split>_predictions.npz,
    die zugehörigen Zeit-/Kalendermetadaten aus <split>_meta.parquet sowie
    optional die Kennzahlentabelle summary_<split>.csv.
    """
    split = split.lower()
    if split not in ("val", "test"):
        raise ValueError(f"Unbekannter Split '{split}'. Erlaubt sind 'val' oder 'test'.")

    # Prognosen und Zielwerte laden: y_true hat Shape (N, HORIZON), jedes Modell ebenso
    npz_path = artifact_dir / f"{split}_predictions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Prognose-Datei nicht gefunden: {npz_path}")

    data = np.load(npz_path)
    y_true = data["y_true"]
    preds = {k: data[k] for k in data.files if k != "y_true"}

    # Ziel-Metadaten (Zeitstempel, Horizontschritt, Wochentag etc.) laden
    meta_path = artifact_dir / f"{split}_meta.parquet"
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta-Datei nicht gefunden: {meta_path}")
    meta_df = pd.read_parquet(meta_path)

    # Summary-CSV kann wahlweise in artifact_dir oder eval_dir liegen
    summary_candidates = [
        artifact_dir / f"summary_{split}.csv",
        eval_dir / f"summary_{split}.csv",
    ]
    summary_path = next((p for p in summary_candidates if p.exists()), None)
    summary_df = pd.read_csv(summary_path) if summary_path is not None else None

    return y_true, preds, meta_df, summary_df


# ==============================================================================
# 3. Diagrammerstellung (Horizont, Wochentag, Beispielprognosen, Übersicht)
# ==============================================================================
def plot_error_by_horizon(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    out_dir: Path,
    split_label: str,
) -> None:
    """Plottet MAE und RMSE über jeden Prognoseschritt (+1h bis +HORIZONh)."""
    horizon = y_true.shape[1]
    steps = np.arange(1, horizon + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for model_name, y_pred in preds.items():
        # Fehler über alle Fenster N hinweg für jeden Horizontschritt k aggregieren
        err = y_true - y_pred
        mae_h = np.mean(np.abs(err), axis=0)
        rmse_h = np.sqrt(np.mean(err**2, axis=0))

        axes[0].plot(steps, mae_h, marker="o", markersize=4, linewidth=1.8, label=model_name)
        axes[1].plot(steps, rmse_h, marker="o", markersize=4, linewidth=1.8, label=model_name)

    axes[0].set_title("MAE nach Prognoseschritt")
    axes[0].set_xlabel("Horizont (+Stunden)")
    axes[0].set_ylabel("MAE")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("RMSE nach Prognoseschritt")
    axes[1].set_xlabel("Horizont (+Stunden)")
    axes[1].set_ylabel("RMSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.suptitle(f"Fehlerentwicklung über den {horizon}h-Horizont ({split_label})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "01_error_by_horizon.png", dpi=160)
    plt.close(fig)


def plot_error_by_dow(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    out_dir: Path,
    split_label: str,
) -> None:
    """Plottet den durchschnittlichen MAE pro Wochentag (Mo bis So) im Modellvergleich."""
    dow_order = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    # Wochentagskürzel aus Spalten wie "0 (Mo)" extrahieren
    dow_short = meta_df["dow"].str.extract(r"\((\w+)\)")[0].to_numpy()

    model_names = list(preds.keys())
    mae_matrix = np.zeros((len(model_names), len(dow_order)), dtype=np.float64)

    for m_idx, name in enumerate(model_names):
        abs_err = np.abs((y_true - preds[name]).ravel())
        for d_idx, d_label in enumerate(dow_order):
            mask = dow_short == d_label
            mae_matrix[m_idx, d_idx] = np.mean(abs_err[mask]) if np.any(mask) else np.nan

    x = np.arange(len(dow_order))
    width = 0.8 / max(len(model_names), 1)

    fig, ax = plt.subplots(figsize=(11, 5))
    for m_idx, name in enumerate(model_names):
        offset = (m_idx - (len(model_names) - 1) / 2.0) * width
        ax.bar(x + offset, mae_matrix[m_idx], width=width, label=name)

    ax.set_title(f"MAE nach Wochentag ({split_label})")
    ax.set_xticks(x)
    ax.set_xticklabels(dow_order)
    ax.set_ylabel("MAE")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "02_error_by_dow.png", dpi=160)
    plt.close(fig)


def plot_sample_forecasts(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    out_dir: Path,
    split_label: str,
) -> None:
    """Plottet 3 über den Split verteilte Beispiel-Horizonte (Ist-Last vs. Modellprognosen)."""
    n_windows = y_true.shape[0]
    sample_indices = np.linspace(0, max(n_windows - 1, 0), num=min(3, n_windows), dtype=int)
    horizon = y_true.shape[1]
    steps = np.arange(1, horizon + 1)

    fig, axes = plt.subplots(len(sample_indices), 1, figsize=(11, 9), sharex=False)
    if len(sample_indices) == 1:
        axes = [axes]

    for ax, w_idx in zip(axes, sample_indices):
        w_meta = meta_df[meta_df["window_idx"] == w_idx].sort_values("horizon_h")
        start_dt = pd.to_datetime(w_meta["datetime"].iloc[0]).strftime("%Y-%m-%d %H:%M")

        ax.plot(steps, y_true[w_idx], color="black", linewidth=2.2, label="Ist (nat_demand)")
        for name, y_pred in preds.items():
            ax.plot(steps, y_pred[w_idx], linewidth=1.4, linestyle="--", label=name)

        ax.set_title(f"Fenster #{w_idx} (Start: {start_dt})")
        ax.set_ylabel("Last")
        tick_step = max(1, horizon // 12)
        ax.set_xticks(steps[::tick_step])
        ax.set_xticklabels([f"+{h}h" for h in steps[::tick_step]])
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Prognoseschritt")
    fig.suptitle(f"Beispielhafte {horizon}h-Prognosen vs. Ist-Verlauf ({split_label})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "03_sample_forecasts.png", dpi=160)
    plt.close(fig)


def plot_summary_overview(
    summary_df: pd.DataFrame | None,
    out_dir: Path,
    split_label: str,
) -> None:
    """Plottet Gesamt-MAE und -RMSE (bzw. Trainingszeit, falls vorhanden) im Modellvergleich."""
    if summary_df is None or summary_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    models = summary_df["model"].tolist()

    axes[0].bar(models, summary_df["mae"], color="#2b6cb0")
    axes[0].set_title(f"Gesamt-MAE ({split_label})")
    axes[0].set_ylabel("MAE")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)

    # Auf dem Test-Split ist train_s meist 0.0 (reine Inferenz); dort ist der Gesamt-RMSE aussagekräftiger
    if split_label.lower() == "test" and "rmse" in summary_df.columns:
        axes[1].bar(models, summary_df["rmse"], color="#2f855a")
        axes[1].set_title(f"Gesamt-RMSE ({split_label})")
        axes[1].set_ylabel("RMSE")
    elif "train_s" in summary_df.columns:
        axes[1].bar(models, summary_df["train_s"], color="#dd6b20")
        axes[1].set_title("Trainingszeit (Sekunden)")
        axes[1].set_ylabel("Sekunden")
    else:
        axes[1].bar(models, summary_df["rmse"], color="#2f855a")
        axes[1].set_title(f"Gesamt-RMSE ({split_label})")
        axes[1].set_ylabel("RMSE")

    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "04_summary_overview.png", dpi=160)
    plt.close(fig)


# ==============================================================================
# 4. Einstiegspunkt
# ==============================================================================
def main() -> None:
    run_tag = build_run_tag()
    split = SPLIT.lower()
    split_label = "Test" if split == "test" else "Validation"

    # Codierte Pfade passend zu den Hyperparametern und zum Split zusammensetzen
    artifact_dir = Path(f"artifacts_{run_tag}")
    eval_dir = Path(f"eval_{split}_{run_tag}")
    plot_dir = Path(f"plots_{split}_{run_tag}")
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("Run-Tag:", run_tag)
    print("Split:", split_label)
    print("Plots werden gespeichert in:", plot_dir.resolve())

    y_true, preds, meta_df, summary_df = load_saved_data(artifact_dir, eval_dir, split)
    plot_error_by_horizon(y_true, preds, plot_dir, split_label)
    plot_error_by_dow(y_true, preds, meta_df, plot_dir, split_label)
    plot_sample_forecasts(y_true, preds, meta_df, plot_dir, split_label)
    plot_summary_overview(summary_df, plot_dir, split_label)
    print("Fertig.")


if __name__ == "__main__":
    main()
