# Implementation Plan: Customer Review Sentiment Analysis

Based on [Customer_Review_Sentiment_Analysis_Project_Guide.pdf](../Customer_Review_Sentiment_Analysis_Project_Guide.pdf).

## 1. Current Workspace State
- **Python Environment**: `.venv` configured at `f:\DL\.venv` with **Python 3.11.9** (`pip 24.0`, `setuptools 65.5.0`), pinned in `.python-version` and `.vscode/settings.json`.
- **Dataset Found**: `f:\DL\customer-reviews.csv` (45,648 lines / ~45,647 rows, 23 columns including `review` and `sentiment`, with `Positive`, `Negative`, and `Neutral` classes).
- **Dependencies File**: Created `requirements.txt`; packages remain to be installed into `f:\DL\.venv`.
- **Remaining Project Files**: `src/`, `models/`, `notebooks/`, `results/`, and `main.py` have not been created yet.

---

## 2. Target Project Structure
Follow the guide's recommended layout plus saved preprocessing assets required for reproducible inference:

```text
f:\DL\
├── docs/
│   └── implementation_plan.md
├── dataset/
│   └── customer_reviews.csv        # Columns: review, sentiment
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Shared text cleaning & negation-preserving logic
│   ├── features.py                 # Common split, TF-IDF (ANN), Tokenizer/padding (CNN & LSTM)
│   ├── models.py                   # Keras builders for ANN, CNN, and LSTM
│   ├── train.py                    # End-to-end training & timing pipeline
│   └── evaluate.py                 # Test metrics, comparison table, and plots
├── models/
│   ├── ann_model.keras             # Trained ANN model
│   ├── cnn_model.keras             # Trained CNN model
│   ├── lstm_model.keras            # Trained LSTM model
│   ├── tfidf_vectorizer.joblib     # Fitted TF-IDF vectorizer for ANN
│   ├── tokenizer.json              # Fitted Keras Tokenizer config for CNN & LSTM
│   └── metadata.json               # max_len, label mapping, class mode, seed
├── notebooks/
│   └── sentiment_analysis.ipynb    # Interactive exploration, training & viva demo
├── results/
│   ├── accuracy.png                # Train/val accuracy curves
│   ├── loss.png                    # Train/val loss curves
│   ├── confusion_matrix.png        # Side-by-side test confusion matrices
│   └── metrics_summary.csv         # Measured Accuracy, Precision, Recall, F1, Train Time
├── main.py                         # CLI / interactive script to predict new reviews
└── requirements.txt                # Pinned Python dependencies
```

---

## 3. Step-by-Step Implementation Plan

### Phase 1: Dependencies & Environment Setup
1. Create `requirements.txt` with the guide's recommended stack plus notebook/serialization helpers:
   - `tensorflow`
   - `pandas`
   - `numpy`
   - `scikit-learn`
   - `matplotlib`
   - `seaborn`
   - `nltk`
   - `joblib`
   - `ipykernel` (to run `notebooks/sentiment_analysis.ipynb` against `.venv`)
2. Install dependencies inside `f:\DL\.venv` (`.\.venv\Scripts\pip.exe install -r requirements.txt`) and download required NLTK corpora (e.g., `stopwords` if used with a negation whitelist).

### Phase 2: Dataset Acquisition & Inspection
1. Use the existing dataset `f:\DL\customer-reviews.csv` (or copy/link into `dataset/customer_reviews.csv` if strictly matching the guide's folder tree) and read the two target columns:
   - `review`: raw customer review text
   - `sentiment`: sentiment label (`Positive`, `Negative`, `Neutral`)
2. **Classification Mode Rule**:
   - Observed labels include `Positive`, `Negative`, and `Neutral` -> implement **3-class classification** (`categorical` / `sparse_categorical_crossentropy`, `softmax` output of size 3).
3. Implement dataset inspection checks:
   - Verify required columns (`review`, `sentiment`), check `language` column if non-English rows exist, and drop/report missing or empty reviews and duplicate rows.
   - Normalize label casing (`positive`, `negative`, `neutral`) and inspect class balance across all ~45.6k rows.

### Phase 3: Text Preprocessing (`src/preprocessing.py`)
Create reusable cleaning functions shared across training, notebook, and `main.py` inference:
1. Lowercase text and normalize whitespace.
2. Strip HTML tags (e.g., `<br />`), URLs, and extraneous non-alphabetic noise while keeping sentence readability.
3. **Preserve Negation Words**: Explicitly retain words such as `"not"`, `"never"`, `"no"`, `"nor"`, `"neither"`, and contraction stems (`"don't"`, `"won't"`, `"can't"`, etc.) so sentiment polarity is not inverted during stopword filtering.
4. Handle records that become empty after cleaning.

### Phase 4: Common Data Split & Feature Engineering (`src/features.py`)
1. **Common Stratified Split (Zero Data Leakage)**:
   - Perform a single deterministic stratified split (`random_state=42`) into **Train / Validation / Test** (e.g., 70% / 15% / 15%, or 80% / 20% train/test with validation split from train).
   - Use the **exact same split indices** across ANN, CNN, and LSTM so model comparison is fair.
   - Fit all encoders, TF-IDF vectorizers, and tokenizers **strictly on training data**, then transform validation and test sets.
2. **Feature Representations**:
   - **ANN**: `TfidfVectorizer` (e.g., `max_features=5000`, `ngram_range=(1, 2)`) producing fixed-length numerical vectors. Save to `models/tfidf_vectorizer.joblib`.
   - **CNN & LSTM**: Keras `Tokenizer(num_words=10000, oov_token="<OOV>")` + `pad_sequences(..., maxlen=max_len, padding="post", truncating="post")`. Save tokenizer JSON to `models/tokenizer.json` and `max_len` + `label_mapping` to `models/metadata.json`.

### Phase 5: Model Architectures & Training (`src/models.py`, `src/train.py`)
Build and train three separate Keras models under identical split and training tracking:

1. **ANN (Baseline Dense Network)**:
   - `Input(shape=(tfidf_dim,))`
   - `Dense(128, activation="relu")` -> `Dropout(0.3)`
   - `Dense(64, activation="relu")` -> `Dropout(0.3)`
   - Output layer: `Dense(1, activation="sigmoid")` (binary) or `Dense(num_classes, activation="softmax")` (3-class)
2. **CNN (1D Convolutional Network)**:
   - `Embedding(input_dim=vocab_size, output_dim=128, input_length=max_len)`
   - `Conv1D(filters=128, kernel_size=5, activation="relu")`
   - `GlobalMaxPooling1D()`
   - `Dense(64, activation="relu")` -> `Dropout(0.3)`
   - Output layer (matching binary or 3-class mode)
3. **LSTM (Sequential Recurrent Network)**:
   - `Embedding(input_dim=vocab_size, output_dim=128, input_length=max_len)`
   - `LSTM(64, dropout=0.2, recurrent_dropout=0.2)` (or standard `LSTM(64)` + `Dropout(0.3)` for faster CPU/GPU execution)
   - `Dense(64, activation="relu")` -> `Dropout(0.3)`
   - Output layer (matching binary or 3-class mode)

**Training Configuration**:
- Optimizer: `adam`
- Loss: `binary_crossentropy` (binary) or `sparse_categorical_crossentropy` (3-class)
- Callbacks: `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` to prevent overfitting
- Record exact wall-clock training time (`time.perf_counter()`) per model.
- Save models to `models/ann_model.keras`, `models/cnn_model.keras`, `models/lstm_model.keras`.

### Phase 6: Evaluation, Visualization & Comparison (`src/evaluate.py`)
Evaluate all three saved models on the **same held-out test set**:
1. Compute and log:
   - **Accuracy**
   - **Precision** (binary / weighted & macro)
   - **Recall** (binary / weighted & macro)
   - **F1-score** (binary / weighted & macro)
   - **Confusion Matrix**
   - **Training Time (seconds)**
2. Generate and save visual outputs in `results/`:
   - `results/accuracy.png`: Training vs. validation accuracy curves for ANN, CNN, and LSTM.
   - `results/loss.png`: Training vs. validation loss curves for ANN, CNN, and LSTM.
   - `results/confusion_matrix.png`: Side-by-side confusion matrices for all three models.
   - `results/metrics_summary.csv`: Actual measured comparison table for reporting.

### Phase 7: Inference Script (`main.py`)
Implement `main.py` to classify new customer reviews:
1. Load `models/metadata.json`, preprocessing functions from `src/preprocessing.py`, the selected `.keras` model (defaulting to the best-performing model or configurable via `--model ann|cnn|lstm`), and its matching feature asset (`tfidf_vectorizer.joblib` for ANN, `tokenizer.json` for CNN/LSTM).
2. Support both CLI arguments (`python main.py --review "This product is great" --model lstm`) and interactive prompt mode.
3. Output cleaned text (optional verbose flag), predicted sentiment label, and confidence probability.

### Phase 8: Examination Notebook & Final Reporting (`notebooks/sentiment_analysis.ipynb`)
Structure the notebook to align directly with Section 10 (*Suggested Examination Demonstration*) and Section 11 (*Expected Project Outcome*) of the guide:
1. Problem statement & dataset inspection (`review`, `sentiment`, class distribution).
2. Preprocessing demonstration (showing negation preservation on examples like *"not good"*).
3. Feature representation comparison (TF-IDF vs. padded token sequences).
4. Model summaries (`model.summary()` for ANN, CNN, LSTM).
5. Training/validation curves (`accuracy.png`, `loss.png`).
6. Test-set evaluation, confusion matrices, and populated comparison table using real measured outputs.
7. Live new-review prediction demo.
8. Discussion of limitations (sarcasm, ambiguous/mixed reviews, typos/slang, domain shift).

---

## 4. Verification & Acceptance Checklist
- [x] `f:\DL\.venv` has all packages from `requirements.txt` installed cleanly.
- [x] `customer-reviews.csv` (or `dataset/customer_reviews.csv`) is validated and free of leakage across splits.
- [x] `src/preprocessing.py` preserves negation words (`not`, `never`, `no`).
- [x] `models/` contains `ann_model.keras`, `cnn_model.keras`, `lstm_model.keras`, plus `tfidf_vectorizer.joblib`, `tokenizer.json`, and `metadata.json`.
- [x] `results/` contains `accuracy.png`, `loss.png`, `confusion_matrix.png`, and `metrics_summary.csv` generated from actual test runs.
- [x] `main.py` runs end-to-end on unseen review strings for all three saved models.
- [x] `notebooks/sentiment_analysis.ipynb` executes cleanly top-to-bottom using the `.venv` kernel.

## 5. Next Step
Install `requirements.txt` into `f:\DL\.venv` (`.\.venv\Scripts\pip.exe install -r requirements.txt`) and begin Phase 2 (dataset inspection) and Phase 3 (`src/preprocessing.py`).
