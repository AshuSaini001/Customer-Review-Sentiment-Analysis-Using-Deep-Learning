# Customer Review Sentiment Analysis (ANN • CNN • LSTM)

Deep Learning NLP project that classifies customer reviews into **Positive**, **Average (Neutral)**, and **Negative** sentiments, compares **ANN**, **CNN**, and **LSTM** on a shared zero-leakage split, and serves predictions through an interactive **Sentiment Analytics Dashboard** and CLI.

## Model Comparison (6,848 Held-Out Test Reviews)

| Model | Input Representation | Parameters | Accuracy | Precision | Recall | F1-Score | Training Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ANN** *(Fastest)* | TF-IDF (`5,000` 1–2 n-grams) | 648,579 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **12.91 s** |
| **CNN** | Token IDs (`max_len=64`) + `Conv1D` | 187,651 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 21.17 s |
| **LSTM** | Token IDs (`max_len=64`) + Masked `LSTM` | 150,915 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 43.73 s |

## Project Structure

```text
├── app.py                      # Web server & REST API for the dashboard
├── main.py                     # CLI & interactive sentiment prediction script
├── requirements.txt            # Python 3.11 dependencies
├── customer-reviews.csv        # Raw dataset (45,647 English reviews)
├── dataset/
│   └── customer_reviews.csv    # Standardized 2-column (review, sentiment) CSV
├── src/
│   ├── dataset.py              # Dataset inspection & standardization
│   ├── preprocessing.py        # Contraction expansion & negation-safe cleaning
│   ├── features.py             # Stratified 70/15/15 split & train-only vectorizers
│   ├── models.py               # Keras ANN, CNN, and LSTM architectures
│   ├── train.py                # Model training & timing pipeline
│   └── evaluate.py             # Test metrics & visualization plots
├── models/                     # Saved .keras models, TF-IDF, tokenizer & metadata
├── frontend/                   # Sentiment Analytics Dashboard (HTML/CSS/JS)
├── notebooks/
│   └── sentiment_analysis.ipynb
├── results/                    # Accuracy/loss curves, confusion matrices, metrics CSV
└── docs/                       # Implementation plan & presentation guide
```

## Setup (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

## Usage

### 1. Run the Web Dashboard
```powershell
python app.py
```
Open `http://127.0.0.1:8000` in your browser to type any review and classify it as **Positive**, **Average**, or **Negative** with confidence bars and live-vs-baseline analytics.

### 2. CLI Prediction
```powershell
python main.py --model all --verbose --review "Not good at all, I would never buy this again."
```

### 3. Retrain & Evaluate Models
```powershell
python -m src.train
python -m src.evaluate
```

## Evaluation Plots

![Accuracy Curves](results/accuracy.png)
![Loss Curves](results/loss.png)
![Confusion Matrices](results/confusion_matrix.png)
