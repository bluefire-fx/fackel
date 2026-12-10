# Vergleich von Vanilla-RNN, GRU und LSTM für die stündliche Stromlastprognose (Panama)

Dieses Repository enthält die Implementierung, Evaluation und Visualisierung eines experimentellen Vergleichs dreier rekurrenter neuronaler Netzarchitekturen (**Vanilla-RNN**, **GRU** und **LSTM**) im Rahmen der Vorlesung Machine Learning an der HS-Aalen.

---

## 1. Projektziel & Fragestellung

Ziel des Projekts ist der direkte, faire Vergleich klassischer und gegateter rekurrenter Architekturen bei der mehrstufigen Zeitreihenprognose (*Direct Multi-Horizon Forecasting*) der nationalen Stromlast (`nat_demand`):

* **Vanilla-RNN:** Klassische rekurrente Zelle mit `tanh`-Aktivierung ohne Gating-Mechanismen.
* **GRU (Gated Recurrent Unit):** Vereinfachte Gating-Architektur (*Update-* und *Reset-Gate*) mit kombiniertem Zell-/Hidden-State.
* **LSTM (Long Short-Term Memory):** Vollständige Gating-Architektur (*Forget-*, *Input-* und *Output-Gate*) mit getrenntem Zellzustand (*Cell State*).

Als Referenz dienen zwei nicht-rekurrente Baselines:
* **Seasonal Naive (`t - 168h`):** Prognostiziert exakt den Lastwert derselben Stunde aus der Vorwoche.
* **Ridge Regression:** Lineares Modell mit $L_2$-Regularisierung auf den geglätteten Eingabefenstern.

---

## 2. Datensatz & Explorative Datenanalyse (EDA)

* **Datensatz:** Stündliche Stromlastdaten aus Panama (`continuous dataset.csv`, Zielvariable: `nat_demand`).
* **Externe EDA-Vorarbeit:** Die explorative Datenanalyse (`eda.py`) basiert auf der veröffentlichten Analyse von **Aaditya Vardhan** auf Kaggle (*Electricity Load Forecasting*).

### Aus der EDA abgeleitete Vorverarbeitung (`load_and_prepare`)
1. **Bereinigung der COVID-Ausreißerperiode:** Daten ab dem `2020-01-07` (dem ersten Dienstag im Januar 2020, ab dem ein deutlicher struktureller Lastabfall sichtbar wird) werden abgeschnitten (`TRUNCATE_COVID_PERIOD = True`), um einen konsistenten Regime-Zeitraum zu modellieren.
2. **Zeitstempel-Normalisierung:** Doppelte Zeitstempel werden aggregiert und die Zeitreihe auf einen lückenlosen Stundentakt (`freq="h"`) gebracht.
3. **Interpolation:** Fehlende Werte werden zeitbasiert interpoliert (`interpolate(method="time")`, Ränder mit `ffill`/`bfill`).
4. **Spike-Bereinigung:** Extreme Einzelschritt-Sprünge in der ersten Differenz (`|z| > 5.0` auf `diff()`) werden als Ausreißer markiert und zeitbasiert interpoliert (`CLEAN_DIFF_SPIKES = True`).
5. **Feature-Reduktion & zyklische Zeitcodierung:** Neben der historischen Last (`nat_demand`) werden ausschließlich zyklische Tages- und Wochenmerkmale (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`) verwendet, um Tages- (`24h`) und Wochenperiodizität (`7d`) stetig ohne Sprung am Zyklusende abzubilden.

---

## 3. Methodik & Modellsetup

* **Chronologischer Split:** `70 %` Training / `15 %` Validation / `15 %` Test (strikt zeitlich getrennt ohne Durchmischen).
* **Skalierung ohne Data Leakage:** `StandardScaler` für Eingabefeatures (`x_scaler`) und Zielvariable (`y_scaler`) werden ausschließlich auf dem Trainings-Split gefittet.
* **Sliding-Window-Formulierung:**
  * **Lookback (`168h`):** 7 Tage historische Daten als Eingabesequenz.
  * **Horizon (`24h`):** Direkte gleichzeitige Vorhersage der nächsten 24 Stunden (`+1h` bis `+24h`) über einen gemeinsamen linearen Output-Head (`Linear(hidden_size, horizon)`).
* **Vergleichbare Architektur-Konfiguration:**
  * `HIDDEN_SIZE = 96`, `NUM_LAYERS = 2`, `DROPOUT = 0.2`
  * Optimizer: `AdamW` (`LR = 1e-3`, `weight_decay = 1e-4`), Loss: `MSELoss`, `GRAD_CLIP = 1.0`, `EPOCHS = 30`, `BATCH_SIZE = 128`, `SEED = 42`
  * Checkpoint-Auswahl jeweils nach dem niedrigsten Validation-Loss.

---

## 4. Repository-Struktur

```text
.
├── electricity-load-forecasting/
│   └── continuous dataset.csv      # Rohdatensatz
├── eda.py                          # Explorative Datenanalyse (nach Aaditya Vardhan, Kaggle)
├── .env                            # Umgebungsvariable ROCM
├── kohle.py                        # Datenaufbereitung, Training (Val) & finale Test-Evaluation
├── plot_test_or_eval_kohle.py      # Visualisierung der Fehlerverläufe & Beispielprognosen
├── plot_convergence_kohle.py             # Visualisierung der Trainings-/Validierungs-Konvergenz
├── artifacts_<run_tag>/            # Gespeicherte Checkpoints (.pt), Scaler, Metadaten & CSVs
├── eval_val_<run_tag>/             # Detaillierte Fehleraufschlüsselung (Validation)
├── eval_test_<run_tag>/            # Detaillierte Fehleraufschlüsselung (Test)
└── plots_<split>_<run_tag>/        # Generierte Diagramme für Präsentation & Auswertung
```

Alle Ausgabeordner kodieren die gewählten Hyperparameter und Vorverarbeitungsflags im Verzeichnisnamen (`<run_tag>`), sodass verschiedene Experimente reproduzierbar und überschneidungsfrei abgelegt werden.

---

## 5. Installation & Ausführung

### Abhängigkeiten installieren
Das Projekt nutzt `uv` mit PyTorch (ROCm oder CPU), NumPy, Pandas, SciPy, scikit-learn, Matplotlib und Seaborn:

```bash
uv sync --extra rocm
```

oder

```bash
uv sync --extra cpu
```

(nvidia cuda ist vermutlich trivial zu ergänzen, aber nicht getestet. Das Projekt lief auf einer radeon rx6600xt unter linux mit der enviromnent variable HSA_OVERRIDE_GFX_VERSION=10.3.0)


### 1. Training, Validation und Test-Evaluation starten
Trainiert die Baselines sowie RNN, GRU und LSTM auf dem Trainings-Split, selektiert die besten Checkpoints anhand des Validation-Splits und führt anschließend die finale Auswertung auf dem Test-Split durch:

```bash
uv run --env-file .env kohle.py
```

### 2. Fehlerverläufe & Prognosen visualisieren
Erzeugt Diagramme für den Fehler über den Prognosehorizont (`+1h` bis `+24h`), nach Wochentag, Beispiel-Tagesverläufe sowie die Gesamtübersicht (in `plot_test_or_eval_kohle.py` über `SPLIT = "test"` bzw. `SPLIT = "val"` steuerbar):

```bash
uv run plot_test_or_eval_kohle.py
```

### 3. Konvergenz über Epochen plotten (optional)
Visualisiert den Verlauf von Trainings- und Validierungs-MSE über alle Epochen anhand der gespeicherten Checkpoints:

```bash
uv run plot_convergence_kohle.py
```

---

## 6. Evaluationsmetriken

Alle Vorhersagen werden vor der Auswertung über `y_scaler.inverse_transform(...)` in die ursprüngliche Last-Einheit zurücktransformiert:
* **MAE** (*Mean Absolute Error*)
* **RMSE** (*Root Mean Squared Error*)
* **MAPE** (*Mean Absolute Percentage Error*)

Zusätzlich schlüsselt `detailed_error_breakdown(...)` MAE und RMSE nach **Prognoseschritt (`+1h` bis `+24h`)**, **Wochentag (`Mo`–`So`)** sowie **Kalenderstatus (`holiday` / `school`)** auf.

---

## 7. Quellen & Danksagung

* **Datensatz** Aguilar Madrid, Ernesto (2021), “Short-term electricity load forecasting (Panama case study)”, Mendeley Data, V1, doi: 10.17632/byx7sztj59.1 (https://www.kaggle.com/datasets/saurabhshahane/electricity-load-forecasting/data)

* **EDA-Vorlage:** Aaditya Vardhan, *Electricity Load Forecasting* (Kaggle) – Die explorative Datenanalyse (`eda.py`) und die daraus abgeleiteten Bereinigungsschritte. (https://www.kaggle.com/code/aadityavardhan/electric-load-forecasting-eda)

* Unterstützung bei Code-Strukturierung, Kommentierung und Dokumentation: Gemini (Large Language Model von Google).
