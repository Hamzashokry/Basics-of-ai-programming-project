[README.md](https://github.com/user-attachments/files/36682046/README.md)
# JobGuard AI: Fake Job Posting Detection

DSC 311 (Basics of AI Programming Skills), Fall 2026. NLP track, detection task.

JobGuard AI detects fraudulent job advertisements. We fine-tune five pretrained Hugging Face encoders and compare them against a TF-IDF + Logistic Regression baseline on the EMSCAD dataset. The comparison covers accuracy, precision, recall, F1, model size and CPU inference time, and the best model is explained with LIME.

> Predictions are research output, not proof of fraud. Always verify an employer independently.

---

## 1. Dataset

- **Source:** EMSCAD, "Real / Fake Job Posting Prediction" (Kaggle): https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Raw size:** 17,880 postings, 866 fraudulent (about 4.8%). The classes are strongly imbalanced, so F1 and recall on the fraud class are our main metrics, not accuracy.
- **Text used:** `title + description + requirements + benefits`, HTML tags stripped, whitespace normalised.
- **Cleaning:** exact (case-insensitive) duplicate texts and texts with conflicting labels were removed to reduce leakage.
- **Split:** stratified 70 / 15 / 15 with `random_state=42`, shared by every model.

| Split | Rows | Real | Fake |
|---|---|---|---|
| Train | 11,078 | 10,594 | 484 |
| Validation | 2,374 | 2,270 | 104 |
| Test | 2,374 | 2,271 | 103 |

The raw CSV is about 50 MB, so it is not committed. Download it from the Kaggle link above and place it at `data/fake_job_postings.csv`, then run notebook 00 to regenerate `train.csv`, `val.csv` and `test.csv`.

**Our variant / model set (recorded as required):** the five encoders below, with the cleaned, de-duplicated text-only variant described above.

## 2. Models compared

| # | Model | Checkpoint |
|---|---|---|
| 0 | Baseline | TF-IDF (1-2 grams) + Logistic Regression |
| 1 | DistilBERT | `distilbert/distilbert-base-uncased` |
| 2 | BERT-base | `google-bert/bert-base-uncased` |
| 3 | RoBERTa | `FacebookAI/roberta-base` |
| 4 | ALBERT | `albert/albert-base-v2` |
| 5 | ELECTRA-small | `google/electra-small-discriminator` |

### Fair-comparison settings (identical for all transformers)

- Same train / validation / test split and `SEED = 42`.
- 3 epochs, learning rate 2e-5, batch size 8 with gradient accumulation 2 (effective 16), weight decay 0.01, `max_length = 256`, fp16.
- Class-weighted cross-entropy to handle the imbalance.
- Best checkpoint chosen by **validation** fraud F1. The decision threshold is also chosen on the validation set (maximising F1 on the precision-recall curve).
- The **test set is used once**, for the final evaluation only.

### Baseline details

TF-IDF with word 1-2 grams, `min_df=3`, `max_features=60000`, sublinear TF, stop words removed (negations kept), then Logistic Regression with balanced class weights. `C` was selected from {0.1, 1, 10} on validation (best `C = 10`).

## 3. Results

Metrics are for the **fraud class** on the held-out **test** set.

| Model | Val F1 | Test F1 | Precision | Recall | Accuracy | Size (MB) | CPU ms / item |
|---|---|---|---|---|---|---|---|
| **Baseline (TF-IDF + LR)** | **0.782** | **0.740** | 0.859 | 0.650 | 0.980 | 3.5 | 0.24 |
| BERT-base | 0.696 | 0.667 | 0.779 | 0.583 | 0.975 | 438.9 | 489 |
| DistilBERT | 0.696 | 0.663 | 0.753 | 0.592 | 0.974 | 268.8 | 258 |
| ALBERT | 0.653 | 0.618 | 0.624 | 0.612 | 0.967 | 49.8 | 689 |
| ELECTRA-small | 0.551 | 0.541 | 0.504 | 0.583 | 0.957 | 55.2 | 97 |
| RoBERTa | 0.476 | 0.433 | 0.544 | 0.359 | 0.959 | 503.4 | 492 |

Full numbers: `results/comparison.csv`. Plot: `results/comparison.png`.

![Model comparison](results/comparison.png)

Confusion matrices: `results/<Model>_confusion.png` (for example `results/baseline_confusion.png`).

**Timing note:** CPU time is batch throughput per item (batch size 16, includes tokenisation), not single-request latency. It was measured in Colab sessions and varies with machine load, so only compare rows measured the same way.

### Discussion

- **Best model: the TF-IDF baseline.** It has the highest validation and test F1, is about 3.5 MB, and is orders of magnitude faster than any transformer. On this dataset the fraud signal is largely lexical (phrases like "earn", "cash", "no experience"), which sparse features capture well.
- **Best transformers:** BERT-base and DistilBERT are nearly tied (validation F1 is identical, test F1 0.667 vs 0.663). DistilBERT is about 40% smaller and about 1.9x faster for almost no loss, so it is the better trade-off of the two.
- **ALBERT** is the smallest of the large models (50 MB) and has the highest transformer recall (0.612), but it is the slowest on CPU and its precision is low. Its selected threshold (0.02) shows its probabilities are poorly calibrated.
- **ELECTRA-small** is the fastest transformer (97 ms) and small (55 MB), but least accurate apart from RoBERTa.
- **RoBERTa underperformed.** Its training loss stayed near 0.69, so it did not converge with the shared hyper-parameters. We report this honestly rather than re-tuning on the test set. A lower learning rate or more epochs would be the first thing to try.
- **Accuracy is misleading** here: predicting "real" for everything already gives about 96%. Fraud F1 and recall tell the real story.
- **Trade-off summary:** accuracy vs size vs speed all favour the baseline in this experiment. The transformers did not pay for their cost, possibly because of limited fraud examples (484 in training), 3 epochs and truncation at 256 tokens.

## 4. Explainability (LIME)

Notebook `07_Explainability.ipynb` explains the validation-selected best model (the baseline) on four held-out test examples. Interactive outputs are saved as `results/lime_<actual>_<predicted>.html`.

| Case | Observation |
|---|---|
| Real, predicted real | All word weights are tiny (below 0.01). No strong scam cues. |
| Fake, predicted fake | Pushed towards fake by `No`, `earn`, `CASH`, `400`, `Internet`, the classic quick-money pattern. |
| Real, predicted fake (false alarm) | Entry-level admin or data-entry words (`entry`, `data`, `Assistant`, `Administrative`, `clerical`) raised the fraud score. The model learned that data-entry roles are often scams. |
| Fake, predicted real (missed) | Formal wording with small, mixed weights. The scam looks like a normal professional posting. |

Limits: LIME approximates local behaviour and does not prove causation, and each case above is a single example.

## 5. Bonus features

| Bonus | Status | Where |
|---|---|---|
| FastAPI backend | Implemented | `api/app.py` |
| Small front end | Implemented (plain HTML) | `api/index.html`, served at `/` |
| Real-time | Implemented: "Live analysis" re-scores while typing (600 ms debounce) | `api/index.html` |
| Quantization | Implemented: dynamic INT8 on DistilBERT | `notebooks/08_Quantization.ipynb` |

### Quantization result (DistilBERT, CPU, test set)

| | Size (MB) | ms / item | Accuracy | F1 |
|---|---|---|---|---|
| FP32 | 267.9 | 412.7 | 0.9739 | 0.663 |
| INT8 | 138.7 | 308.7 | 0.9726 | 0.611 |

Size drops by about 48% and speed improves by about 25%, at a cost of about 5 F1 points. The threshold was not re-tuned after quantization, which could recover part of the loss.

## 6. Repository structure

```
JobGuard/
├── api/                    FastAPI app (app.py) and front end (index.html)
├── data/                   train.csv, val.csv, test.csv (raw CSV downloaded separately)
├── docs/                   Project_Report.md, Discussion_Guide.md
├── models/                 baseline.joblib, one folder per fine-tuned model
├── notebooks/
│   ├── 00_Data_and_Baseline.ipynb   EDA, preprocessing, baseline
│   ├── 01_DistilBERT.ipynb
│   ├── 02_BERT.ipynb
│   ├── 03_RoBERTa.ipynb
│   ├── 04_ALBERT.ipynb
│   ├── 05_ELECTRA.ipynb
│   ├── 06_Comparison.ipynb          comparison table and chart
│   ├── 07_Explainability.ipynb      LIME
│   └── 08_Quantization.ipynb        INT8 bonus
├── results/                metrics (json/csv), confusion matrices, LIME html
├── requirements.txt
└── README.md
```

Every model has its own executed Jupyter notebook with markdown explanations and visible outputs.

## 7. Setup and how to run

### Python version and dependencies

Python 3.11 or newer.

```bash
python -m venv venv
# Windows:  venv\Scripts\activate        Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `scikit-learn==1.8.0`. The baseline was saved with that version, and other versions fail to load it (`multi_class` attribute error).

### Run the notebooks (Google Colab)

1. Upload the project folder to Google Drive.
2. Open a notebook with Google Colaboratory.
3. For notebooks 01 to 05: **Runtime → Change runtime type → T4 GPU**. Notebooks 00, 06, 07 and 08 run on CPU.
4. Add this as the **first cell** of every notebook (adjust the path to where you put the folder):

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/JobGuard
```

5. Run order: `00` → `01` to `05` (any order, ideally one member each) → `06` → `07` → `08`.
6. Do not tune anything using test results.

Approximate run time on a free T4: DistilBERT 5 min, BERT 9.5 min, RoBERTa 10 min, ALBERT 10.5 min, ELECTRA-small a few minutes. The CPU timing cell at the end of each notebook can take 10 to 20 minutes.

### Run the API and front end (local)

From the project root:

```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

- Front end: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Models are loaded **once at startup**. The service loads every model folder found in `models/`, so all five transformers need enough RAM. To save memory, remove the folders you do not need.

**Endpoints**

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and the list of loaded models |
| POST | `/predict` | Classify a job advertisement |

Example request:

```json
{ "text": "Earn 400 dollars daily from home. No experience needed.", "model": "baseline" }
```

Example response:

```json
{
  "model": "baseline",
  "label": "FAKE",
  "confidence": 0.93,
  "fraud_probability": 0.93,
  "threshold": 0.639,
  "warning": "Model score is not proof of fraud."
}
```

`model` is optional; if omitted the validation-selected best model is used. Empty text returns 422 and an unknown model returns 404.

## 8. Saved models

Large model weights are not committed to Git.

Place the folders under `models/` (`models/DistilBERT/`, `models/BERT/`, and so on). `baseline.joblib` and the metric files are small and are included in the repository.

## 9. Limitations

- Near-duplicate postings and company-level leakage may remain after exact-duplicate removal.
- Historical English data from one source may not generalise to new scams.
- Inputs are truncated at 256 tokens, so later fields can be cut off.
- Scores are not calibrated probabilities (see ALBERT's very low threshold).
- Only 103 fraud examples in the test set, so F1 differences of a few points are within noise.
- Single seed and a small hyper-parameter budget. RoBERTa in particular would need more tuning.

## 10. Team roles

| Member | ID | Role | Model |
|---|---|---|---|
| Ayman Mahmoud mostafa hassan elbolok | [931240051] | 01_DistilBERT | 
| Mohab Walid Ramadan Abdelhamid | [931240379] | 02_BERT |
| Hamza Mohamed Shokry Mohamed | [931240114] | 03_RoBERTa |
|  Ehab Nady Gerges  | [931240054] | 04_ALBERT |
| Ahmed Yasser Metwally | [931260186] | 05_ELECTRA |

Each member committed their own work to GitHub.

## 11. Acknowledgements

Dataset: EMSCAD, University of the Aegean (via Kaggle). Models: Hugging Face Transformers.
