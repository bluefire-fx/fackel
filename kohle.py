import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ==============================================================================
# 1. Zentrale Konfiguration & Hyperparameter
# ==============================================================================
CSV_PATH = "electricity-load-forecasting/continuous dataset.csv"  # Pfad zum Rohdatensatz
TARGET_COL = "nat_demand"  # Zielvariable: nationale Stromlast (stündlich)

LOOKBACK = 168  # Eingabefenster in Stunden (168h = 7 Tage Historie als Kontext)
HORIZON = 24    # Prognosehorizont in Stunden (+1h bis +24h in einem Schritt)

BATCH_SIZE = 128  # Anzahl Zeitfenster pro Mini-Batch beim Training/Inferenz
EPOCHS = 30       # Maximale Anzahl an Trainingsdurchläufen über das Trainingsset
LR = 1e-3         # Lernrate für den AdamW-Optimizer
GRAD_CLIP = 1.0   # Max. L2-Norm der Gradienten gegen exploding gradients (v. a. RNN)

HIDDEN_SIZE = 96  # Dimension des versteckten Zustands (Hidden State) der RNN/GRU/LSTM-Zellen
NUM_LAYERS = 2    # Anzahl gestapelter rekursiver Schichten
DROPOUT = 0.2     # Dropout-Rate zwischen rekursiven Layern (wenn NUM_LAYERS > 1) und vor dem Output-Head
SEED = 42         # Seed für reproduzierbare Initialisierung und Shuffle-Reihenfolge

# EDA-gestützte Vorverarbeitungsparameter (nach Aaditya Vardhan, Kaggle)
TRUNCATE_COVID_PERIOD = True   # Daten ab dem COVID-Einbruch abschneiden
CUTOFF_DATE = "2020-01-07"     # Erster Dienstag 2020 als Schnittkante
CLEAN_DIFF_SPIKES = True       # Extreme Einzelschritt-Sprünge in der 1. Differenz bereinigen
SPIKE_Z_THRESH = 5.0           # Z-Score-Schwelle auf diff() zur Erkennung extremer Spikes


def build_run_tag() -> str:
    """Erzeugt ein eindeutiges Tag aus den wichtigsten Hyperparametern für Ordnernamen."""
    covid_tag = "nocovid" if TRUNCATE_COVID_PERIOD else "fullperiod"
    spike_tag = f"despike{SPIKE_Z_THRESH:g}" if CLEAN_DIFF_SPIKES else "rawspikes"
    lr_tag = f"{LR:.0e}".replace("+", "")
    return (
        f"lb{LOOKBACK}_h{HORIZON}_"
        f"hs{HIDDEN_SIZE}_nl{NUM_LAYERS}_do{DROPOUT:g}_"
        f"ep{EPOCHS}_lr{lr_tag}_bs{BATCH_SIZE}_s{SEED}_"
        f"{covid_tag}_{spike_tag}"
    )


def set_seed(seed: int) -> None:
    """Setzt Seeds für NumPy und PyTorch (inkl. GPU/ROCm), um Läufe vergleichbar zu machen."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. Datenladen & EDA-basierte Aufbereitung
# ==============================================================================
def load_and_prepare(
    csv_path: str,
    truncate_covid_period: bool = TRUNCATE_COVID_PERIOD,
    cutoff_date: str = CUTOFF_DATE,
    clean_diff_spikes: bool = CLEAN_DIFF_SPIKES,
    spike_z_thresh: float = SPIKE_Z_THRESH,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Lädt die stündliche Stromlast-CSV, wendet die aus der EDA abgeleiteten
    Bereinigungsschritte an und erzeugt zyklische Zeitmerkmale.

    Abgeleitet aus der EDA von Aaditya Vardhan (Kaggle):
    - Abschneiden der COVID-Ausreißerperiode ab 2020-01-07 (optional)
    - Aggregation doppelter Zeitstempel & lückenloser Stundentakt (freq="h")
    - Zeitbasierte Interpolation fehlender Werte
    - Erkennung & Interpolation starker Sprünge in der ersten Differenz (|z| > Schwelle)
    """
    df = pd.read_csv(csv_path)

    # Zeitstempel parsen und chronologisch sortieren
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")

    # Doppelte Zeitstempel aggregieren (Mittelwert über numerische Spalten),
    # damit beim Reindexieren auf einen exakten Stundentakt keine Mehrdeutigkeiten bleiben
    if df["datetime"].duplicated().any():
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df = df.groupby("datetime", as_index=True)[numeric_cols].mean()
    else:
        df = df.set_index("datetime")

    # COVID-Ausreißerperiode ab dem 07.01.2020 abschneiden (wie in der EDA beobachtet)
    if truncate_covid_period:
        df = df[df.index < pd.Timestamp(cutoff_date)]

    # Auf lückenlosen stündlichen Index bringen, damit zeitbasierte Interpolation
    # echte Zeitabstände berücksichtigt und fehlende Stunden sichtbar macht
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)

    # Zyklische Zeitfeatures für Tages- (24h) und Wochenrhythmus (7d):
    # (sin, cos) bildet Zyklen stetig auf einen Kreis ab (kein Sprung von 23h -> 0h oder So -> Mo)
    hour = df.index.hour
    dow = df.index.day_of_week
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Reduziertes Feature-Set: historische Zielgröße + zyklische Tages-/Wochenzeit
    base_features = [
        TARGET_COL,
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]
    available_features = [c for c in base_features if c in df.columns]

    # Fehlende Werte zuerst zeitbasiert interpolieren; Randwerte per ffill/bfill schließen
    for col in available_features:
        df[col] = df[col].interpolate(method="time").ffill().bfill()

    # EDA-Punkt 6: Extreme Einzelschritt-Sprünge in der ersten Differenz (y[t] - y[t-1])
    # als NaN markieren und zeitbasiert interpolieren, damit Ausreißer das Training nicht verzerren
    if clean_diff_spikes and TARGET_COL in df.columns:
        dx = df[TARGET_COL].diff()
        valid_dx = dx.dropna()
        if len(valid_dx) > 0 and valid_dx.std() > 0:
            z_scores = np.abs(stats.zscore(valid_dx.to_numpy(dtype=np.float64)))
            spike_timestamps = valid_dx.index[z_scores > spike_z_thresh]
            if len(spike_timestamps) > 0:
                df.loc[spike_timestamps, TARGET_COL] = np.nan
                df[TARGET_COL] = (
                    df[TARGET_COL].interpolate(method="time").ffill().bfill()
                )

    for col in available_features:
        df[col] = df[col].astype(np.float32)

    return df[available_features], available_features


# ==============================================================================
# 3. Sliding-Window-Erzeugung & Metriken
# ==============================================================================
def make_windows(
    x_scaled: np.ndarray,
    y_raw: np.ndarray,
    y_scaled: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Schneidet eine Zeitreihe in überlappende Eingabe-/Ziel-Fenster:
    - X:       Shape (N, lookback, num_features)  -> historische Features [start : start+lookback]
    - Y_sc:    Shape (N, horizon)               -> skalierte Zielwerte [start+lookback : start+lookback+horizon]
    - Y_raw:   Shape (N, horizon)               -> unskalierte Zielwerte in Original-Einheit für Metriken
    """
    n_total = len(y_raw)
    max_start = n_total - lookback - horizon + 1
    if max_start <= 0:
        raise ValueError("Zeitreihe ist zu kurz für Lookback + Horizon.")

    xs, ys_scaled, ys_raw = [], [], []
    for start in range(max_start):
        end_in = start + lookback
        end_out = end_in + horizon
        xs.append(x_scaled[start:end_in])
        ys_scaled.append(y_scaled[end_in:end_out])
        ys_raw.append(y_raw[end_in:end_out])

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys_scaled, dtype=np.float32),
        np.asarray(ys_raw, dtype=np.float32),
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Berechnet MAE, RMSE und MAPE über alle Prognosewerte hinweg."""
    yt = y_true.ravel()
    yp = y_pred.ravel()
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    mape = float(np.mean(np.abs((yt - yp) / np.clip(np.abs(yt), 1e-6, None))) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def metric_pair(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Hilfsfunktion für Stichprobengröße, MAE und RMSE einer Teilgruppe."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    return {
        "n": int(yt.size),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
    }


def seasonal_naive_from_series(
    y_raw: np.ndarray,
    lookback: int,
    horizon: int,
    lag: int = 168,
) -> np.ndarray:
    """
    Saisonale Naive-Baseline (Standardwert: lag = 168h = exakt eine Woche zuvor):
    Für jeden Zielzeitpunkt t_out wird y_raw[t_out - lag] als Prognose verwendet.
    Funktioniert unabhängig davon, ob horizon kleiner oder größer als lookback ist.
    """
    n_total = len(y_raw)
    max_start = n_total - lookback - horizon + 1
    if max_start <= 0:
        raise ValueError("Zeitreihe ist zu kurz für Lookback + Horizon.")

    starts = np.arange(max_start)[:, None]
    steps = np.arange(horizon)[None, :]
    target_idx = starts + lookback + steps
    lag_idx = target_idx - lag

    if np.any(lag_idx < 0):
        raise ValueError(
            f"Lag ({lag}h) greift vor den Split-Anfang hinaus; Lookback erhöhen oder Split-Start anpassen."
        )

    return y_raw[lag_idx].astype(np.float32)


# ==============================================================================
# 4. Rekurrente Modellarchitekturen (RNN, GRU, LSTM)
# ==============================================================================
class RecurrentForecaster(nn.Module):
    """
    Einheitlicher Wrapper für Vanilla-RNN, GRU und LSTM mit Direct Multi-Horizon-Head:
    Nutzt den letzten versteckten Zustand (out[:, -1, :]) am Ende des Lookback-Fensters,
    um alle `horizon` Schritte (+1h .. +HORIZONh) gleichzeitig vorherzusagen.
    """

    def __init__(
        self,
        cell_type: str,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        horizon: int,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        cell_type = cell_type.lower()
        rnn_dropout = dropout if num_layers > 1 else 0.0

        if cell_type == "rnn":
            self.rnn = nn.RNN(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                nonlinearity="tanh",
                dropout=rnn_dropout,
            )
        elif cell_type == "gru":
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif cell_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        else:
            raise ValueError(f"Unbekannter cell_type: {cell_type}")

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, lookback, features) -> out: (batch, lookback, hidden_size)
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden)


def count_trainable_params(model: nn.Module) -> int:
    """Zählt alle trainierbaren Parameter eines PyTorch-Modells."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sync_device(device: torch.device) -> None:
    """Synchronisiert GPU/ROCm-Streams für verlässliche Zeitmessungen."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def save_recurrent_checkpoint(
    out_dir: Path,
    cell_type: str,
    state_dict: dict[str, torch.Tensor],
    model_cfg: dict[str, int | float | str],
    best_val_loss: float,
    train_losses_hist: list[float],
    val_losses_hist: list[float],
) -> Path:
    """Speichert den besten Modellzustand und (nach Validation-Loss) samt Konfiguration. Zusätzlich auch der Loss Verlauf wird abgespeichert."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{cell_type.lower()}_best.pt"
    torch.save(
        {
            "cell_type": cell_type.lower(),
            "model_cfg": model_cfg,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses_hist,
            "val_losses": val_losses_hist,
            "state_dict": state_dict,
        },
        ckpt_path,
    )
    return ckpt_path


def load_recurrent_model(ckpt_path: Path, device: torch.device) -> RecurrentForecaster:
    """Lädt ein gespeichertes .pt-Checkpoint und versetzt es in den Eval-Modus."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["model_cfg"]
    model = RecurrentForecaster(
        cell_type=str(cfg["cell_type"]),
        input_size=int(cfg["input_size"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        horizon=int(cfg["horizon"]),
        dropout=float(cfg["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def predict_recurrent(
    model: nn.Module,
    x_windows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Führt batched Inferenz auf einem Fenster-Array X der Form (N, lookback, features) aus."""
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_windows)),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.vstack(preds)


# ==============================================================================
# 5. Detaillierte Fehleraufschlüsselung (Horizont, Wochentag, Feiertag/Schule)
# ==============================================================================
def build_target_meta(df_split: pd.DataFrame, lookback: int, horizon: int) -> pd.DataFrame:
    """
    Erzeugt für jedes Element (window_idx, step_idx) in Y_raw (Shape: N x horizon)
    die zugehörigen Ziel-Zeitstempel, Horizontschritte (+1h..+horizon), Wochentage und Flags.
    """
    n_total = len(df_split)
    max_start = n_total - lookback - horizon + 1
    if max_start <= 0:
        raise ValueError("Split ist zu kurz für Lookback + Horizon.")

    starts = np.arange(max_start)[:, None]
    steps = np.arange(horizon)[None, :]
    target_indices = starts + lookback + steps  # Shape: (N, horizon)

    flat_idx = target_indices.ravel()
    dt_vals = df_split.index[flat_idx]
    holiday_vals = (
        df_split["holiday"].to_numpy()[flat_idx]
        if "holiday" in df_split.columns
        else np.zeros_like(flat_idx)
    )
    school_vals = (
        df_split["school"].to_numpy()[flat_idx]
        if "school" in df_split.columns
        else np.zeros_like(flat_idx)
    )

    dow_names = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    dow_num = dt_vals.day_of_week
    dow_label = [f"{d} ({dow_names[d]})" for d in dow_num]

    holiday_int = np.rint(holiday_vals).astype(int)
    school_int = np.rint(school_vals).astype(int)
    regime_label = [f"holiday={h}, school={s}" for h, s in zip(holiday_int, school_int)]

    return pd.DataFrame({
        "window_idx": np.repeat(np.arange(max_start), horizon),
        "horizon_h": np.tile(np.arange(1, horizon + 1), max_start),
        "datetime": dt_vals,
        "dow_num": dow_num,
        "dow": dow_label,
        "holiday": holiday_int,
        "school": school_int,
        "calendar_regime": regime_label,
    })


def detailed_error_breakdown(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame,
    export_dir: str | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Berechnet MAE und RMSE aufgeschlüsselt nach:
      1. Prognoseschritt (+1h bis +horizon)
      2. Wochentag (Mo-So)
      3. Feiertag (holiday 0/1) und Schulzeit (school 0/1) bzw. Kombinationen
    """
    yt_flat = np.asarray(y_true, dtype=np.float64).ravel()
    yp_flat = np.asarray(y_pred, dtype=np.float64).ravel()

    df_eval = meta_df.copy()
    df_eval["y_true"] = yt_flat
    df_eval["y_pred"] = yp_flat
    df_eval["abs_err"] = np.abs(yt_flat - yp_flat)
    df_eval["sq_err"] = (yt_flat - yp_flat) ** 2

    def _agg(group_col: str) -> pd.DataFrame:
        grouped = (
            df_eval.groupby(group_col, sort=False, observed=False)
            .agg(
                n=("abs_err", "size"),
                mae=("abs_err", "mean"),
                mse=("sq_err", "mean"),
            )
            .reset_index()
        )
        grouped["rmse"] = np.sqrt(grouped["mse"])
        grouped["model"] = model_name
        return grouped[["model", group_col, "n", "mae", "rmse"]]

    by_horizon = _agg("horizon_h").sort_values("horizon_h").reset_index(drop=True)
    by_dow = _agg("dow").sort_values("dow", key=lambda s: [int(x.split()[0]) for x in s]).reset_index(drop=True)
    by_holiday = _agg("holiday").sort_values("holiday").reset_index(drop=True)
    by_school = _agg("school").sort_values("school").reset_index(drop=True)
    by_regime = _agg("calendar_regime").sort_values("calendar_regime").reset_index(drop=True)

    print(f"\n=== Fehleranalyse: {model_name} ===")
    print("\n-- Nach Prognoseschritt --")
    print(by_horizon.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n-- Nach Wochentag --")
    print(by_dow.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n-- Nach Feiertag (holiday) --")
    print(by_holiday.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n-- Nach Schulzeit (school) --")
    print(by_school.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n-- Nach Kombination (holiday / school) --")
    print(by_regime.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    if export_dir is not None:
        out_path = Path(export_dir) / model_name.lower().replace(" ", "_")
        out_path.mkdir(parents=True, exist_ok=True)
        by_horizon.to_csv(out_path / "by_horizon.csv", index=False)
        by_dow.to_csv(out_path / "by_dow.csv", index=False)
        by_holiday.to_csv(out_path / "by_holiday.csv", index=False)
        by_school.to_csv(out_path / "by_school.csv", index=False)
        by_regime.to_csv(out_path / "by_regime.csv", index=False)

    return {
        "by_horizon": by_horizon,
        "by_dow": by_dow,
        "by_holiday": by_holiday,
        "by_school": by_school,
        "by_regime": by_regime,
    }


def train_and_eval_recurrent(
    cell_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    x_val_windows: np.ndarray,
    y_val_raw: np.ndarray,
    y_scaler: StandardScaler,
    val_meta: pd.DataFrame,
    input_size: int,
    device: torch.device,
    artifact_dir: Path,
    eval_dir: Path,
) -> tuple[dict[str, float | int | str], np.ndarray]:
    """Trainiert ein rekursives Modell, sichert den besten Checkpoint und evaluiert auf Validation."""
    set_seed(SEED)
    model_cfg = {
        "cell_type": cell_type.lower(),
        "input_size": input_size,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "horizon": HORIZON,
        "dropout": DROPOUT,
    }
    model = RecurrentForecaster(**model_cfg).to(device)

    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None

    train_losses_hist: list[float] = []
    val_losses_hist: list[float] = []

    sync_device(device)
    t0 = time.perf_counter()

    for _epoch in range(1, EPOCHS + 1):
        model.train()
        batch_train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            batch_train_losses.append(loss.item())

        train_loss = float(np.mean(batch_train_losses))
        train_losses_hist.append(train_loss)

        # Validation-Loss am Ende jeder Epoche ohne Gradienten bestimmen
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))
        val_losses_hist.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
        save_recurrent_checkpoint(
            out_dir=artifact_dir,
            cell_type=cell_type,
            state_dict=best_weights,
            model_cfg=model_cfg,
            best_val_loss=best_val_loss,
            train_losses_hist=train_losses_hist,
            val_losses_hist=val_losses_hist,
        )

    preds_sc = predict_recurrent(model, x_val_windows, batch_size=BATCH_SIZE, device=device)
    pred_val = y_scaler.inverse_transform(preds_sc)
    model_label = cell_type.upper()
    metrics = compute_metrics(y_val_raw, pred_val)

    detailed_error_breakdown(
        model_name=model_label,
        y_true=y_val_raw,
        y_pred=pred_val,
        meta_df=val_meta,
        export_dir=str(eval_dir),
    )

    row = {
        "model": model_label,
        "params": n_params,
        "train_s": elapsed_s,
        **metrics,
    }
    return row, pred_val

def log_split_overview(
    splits: dict[str, tuple[pd.DataFrame, np.ndarray]],
    lookback: int,
    horizon: int,
) -> None:
    """Gibt Zeitraum, Stundenzahl und Anzahl erzeugter Fenster pro Split aus."""
    print(
        f"\n--- Split-Übersicht (LOOKBACK={lookback}h, HORIZON={horizon}h, "
        f"Fensterlänge={lookback + horizon}h) ---"
    )
    for name, (df_part, x_win) in splits.items():
        start_dt = df_part.index.min()
        end_dt = df_part.index.max()
        print(
            f"{name:5s} | {start_dt} -> {end_dt} | "
            f"Stunden: {len(df_part):5d} | Fenster (N): {len(x_win):5d}"
        )

# ==============================================================================
# 6. Hauptablauf: Train & Validation + Finale Test-Auswertung
# ==============================================================================
def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_tag = build_run_tag()

    # Alle Ausgabeverzeichnisse mit den Hyperparametern im Namen anlegen
    artifact_dir = Path(f"artifacts_{run_tag}")
    eval_val_dir = Path(f"eval_val_{run_tag}")
    eval_test_dir = Path(f"eval_test_{run_tag}")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    eval_val_dir.mkdir(parents=True, exist_ok=True)
    eval_test_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Run-Tag:", run_tag)
    print("Artifacts-Verzeichnis:", artifact_dir)

    df, feature_cols = load_and_prepare(CSV_PATH)

    # Chronologischer Split: 70 % Train / 15 % Validation / 15 % Test (kein Shuffling über Zeit)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    # Scaler ausschließlich auf dem Trainings-Split fitten, um Data Leakage zu vermeiden
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_train_sc = x_scaler.fit_transform(df_train[feature_cols].to_numpy(dtype=np.float32))
    x_val_sc = x_scaler.transform(df_val[feature_cols].to_numpy(dtype=np.float32))
    x_test_sc = x_scaler.transform(df_test[feature_cols].to_numpy(dtype=np.float32))

    y_train_raw = df_train[TARGET_COL].to_numpy(dtype=np.float32)
    y_val_raw = df_val[TARGET_COL].to_numpy(dtype=np.float32)
    y_test_raw = df_test[TARGET_COL].to_numpy(dtype=np.float32)

    y_train_sc = y_scaler.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
    y_val_sc = y_scaler.transform(y_val_raw.reshape(-1, 1)).ravel()
    y_test_sc = y_scaler.transform(y_test_raw.reshape(-1, 1)).ravel()

    # Sliding Windows für Train, Validation und Test erzeugen
    X_tr, Y_tr_sc, _ = make_windows(x_train_sc, y_train_raw, y_train_sc, LOOKBACK, HORIZON)
    X_va, Y_va_sc, Y_va_raw = make_windows(x_val_sc, y_val_raw, y_val_sc, LOOKBACK, HORIZON)
    X_te, _, Y_te_raw = make_windows(x_test_sc, y_test_raw, y_test_sc, LOOKBACK, HORIZON)

    log_split_overview(
            splits={
                "train": (df_train, X_tr),
                "val": (df_val, X_va),
                "test": (df_test, X_te),
            },
            lookback=LOOKBACK,
            horizon=HORIZON,
        )

    # Vorverarbeitungsmetadaten und Scaler speichern
    with open(artifact_dir / "preprocess_meta.pkl", "wb") as f:
        pickle.dump(
            {
                "run_tag": run_tag,
                "feature_cols": feature_cols,
                "target_col": TARGET_COL,
                "lookback": LOOKBACK,
                "horizon": HORIZON,
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
            },
            f,
        )

    val_meta = build_target_meta(df_val, LOOKBACK, HORIZON)
    test_meta = build_target_meta(df_test, LOOKBACK, HORIZON)
    val_meta.to_parquet(artifact_dir / "val_meta.parquet", index=False)
    test_meta.to_parquet(artifact_dir / "test_meta.parquet", index=False)

    # --------------------------------------------------------------------------
    # A) Validation-Auswertung (Baselines + Training von RNN, GRU, LSTM)
    # --------------------------------------------------------------------------
    val_results: list[dict[str, float | int | str]] = []
    val_preds_by_model: dict[str, np.ndarray] = {}

    # 1. Baseline: Seasonal Naive (t - 168h) auf Validation
    pred_naive_val = seasonal_naive_from_series(y_val_raw, LOOKBACK, HORIZON, lag=168)
    val_results.append({
        "model": "Seasonal Naive",
        "params": 0,
        "train_s": 0.0,
        **compute_metrics(Y_va_raw, pred_naive_val),
    })
    val_preds_by_model["Seasonal Naive"] = pred_naive_val
    detailed_error_breakdown(
        "Seasonal Naive", Y_va_raw, pred_naive_val, val_meta, export_dir=str(eval_val_dir)
    )

    # 2. Baseline: Ridge Regression auf geglätteten Fenstern
    t0 = time.perf_counter()
    ridge = Ridge(alpha=100.0)
    ridge.fit(X_tr.reshape(len(X_tr), -1), Y_tr_sc)
    pred_ridge_val = y_scaler.inverse_transform(ridge.predict(X_va.reshape(len(X_va), -1)))
    val_results.append({
        "model": "Ridge",
        "params": int(ridge.coef_.size + ridge.intercept_.size),
        "train_s": time.perf_counter() - t0,
        **compute_metrics(Y_va_raw, pred_ridge_val),
    })
    val_preds_by_model["Ridge"] = pred_ridge_val
    detailed_error_breakdown(
        "Ridge", Y_va_raw, pred_ridge_val, val_meta, export_dir=str(eval_val_dir)
    )

    with open(artifact_dir / "ridge_model.pkl", "wb") as f:
        pickle.dump(ridge, f)

    # DataLoader für RNN / GRU / LSTM
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr_sc)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va_sc)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    for arch in ("rnn", "gru", "lstm"):
        row, pred_arch_val = train_and_eval_recurrent(
            cell_type=arch,
            train_loader=train_loader,
            val_loader=val_loader,
            x_val_windows=X_va,
            y_val_raw=Y_va_raw,
            y_scaler=y_scaler,
            val_meta=val_meta,
            input_size=X_tr.shape[2],
            device=device,
            artifact_dir=artifact_dir,
            eval_dir=eval_val_dir,
        )
        val_results.append(row)
        val_preds_by_model[str(row["model"])] = pred_arch_val

    np.savez_compressed(
        artifact_dir / "val_predictions.npz",
        y_true=Y_va_raw,
        **val_preds_by_model,
    )

    summary_val = pd.DataFrame(val_results)
    summary_val.to_csv(artifact_dir / "summary_val.csv", index=False)
    print("\n--- Validation-Ergebnisse ---")
    print(summary_val.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    # --------------------------------------------------------------------------
    # B) Finale Test-Auswertung mit den echten Testdaten (df_test / X_te / Y_te_raw)
    # --------------------------------------------------------------------------
    test_results: list[dict[str, float | int | str]] = []
    test_preds_by_model: dict[str, np.ndarray] = {}

    # 1. Seasonal Naive auf Testdaten
    pred_naive_test = seasonal_naive_from_series(y_test_raw, LOOKBACK, HORIZON, lag=168)
    test_results.append({
        "model": "Seasonal Naive",
        "params": 0,
        "train_s": 0.0,
        **compute_metrics(Y_te_raw, pred_naive_test),
    })
    test_preds_by_model["Seasonal Naive"] = pred_naive_test
    detailed_error_breakdown(
        "Seasonal Naive", Y_te_raw, pred_naive_test, test_meta, export_dir=str(eval_test_dir)
    )

    # 2. Ridge auf Testdaten
    pred_ridge_test = y_scaler.inverse_transform(ridge.predict(X_te.reshape(len(X_te), -1)))
    test_results.append({
        "model": "Ridge",
        "params": int(ridge.coef_.size + ridge.intercept_.size),
        "train_s": 0.0,
        **compute_metrics(Y_te_raw, pred_ridge_test),
    })
    test_preds_by_model["Ridge"] = pred_ridge_test
    detailed_error_breakdown(
        "Ridge", Y_te_raw, pred_ridge_test, test_meta, export_dir=str(eval_test_dir)
    )

    # 3. Gespeicherte beste RNN / GRU / LSTM Checkpoints mit X_te füttern und auf Y_te_raw prüfen
    for arch in ("rnn", "gru", "lstm"):
        ckpt_path = artifact_dir / f"{arch}_best.pt"
        model = load_recurrent_model(ckpt_path, device)
        pred_arch_test_sc = predict_recurrent(model, X_te, batch_size=BATCH_SIZE, device=device)
        pred_arch_test = y_scaler.inverse_transform(pred_arch_test_sc)
        model_label = arch.upper()

        test_results.append({
            "model": model_label,
            "params": count_trainable_params(model),
            "train_s": 0.0,
            **compute_metrics(Y_te_raw, pred_arch_test),
        })
        test_preds_by_model[model_label] = pred_arch_test
        detailed_error_breakdown(
            model_label, Y_te_raw, pred_arch_test, test_meta, export_dir=str(eval_test_dir)
        )

    np.savez_compressed(
        artifact_dir / "test_predictions.npz",
        y_true=Y_te_raw,
        **test_preds_by_model,
    )

    summary_test = pd.DataFrame(test_results)
    summary_test.to_csv(artifact_dir / "summary_test.csv", index=False)
    print("\n--- Finale Test-Ergebnisse ---")
    print(summary_test.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))


if __name__ == "__main__":
    main()
