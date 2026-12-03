# Customer Review Sentiment Analysis — Presentation Master Document (For PPT Generation)

> **Instructions for PPT Generator AI:**
> Convert each `## Slide X:` section below into one clean presentation slide. Use the **Title**, **Subtitle**, **On-Slide Bullet Points**, **Tables**, and **Visual / Chart Suggestions** directly as slide content, and place **Speaker Notes** into the presenter notes section. Do not alter or invent numerical metrics—all accuracies, parameter counts, dataset counts, and timings below are measured outputs from this project.
>
> **Recommended Visual Theme:** Clean light background (`#F7F8FA`), white cards (`#FFFFFF`), deep indigo-purple accent (`#6F42C1` / `#59418C`), and semantic sentiment colors: Green (`#68B674` = Positive), Amber (`#F1C744` = Average/Neutral), Red (`#DF4B5F` = Negative).

---

## Slide 1: Title Slide
- **Title:** Customer Review Sentiment Analysis Using Deep Learning
- **Subtitle:** Comparative Study of ANN, CNN, and LSTM with an Interactive Real-Time Analytics Dashboard
- **Metadata / Footer:**
  - Domain: Natural Language Processing (NLP) & Deep Learning
  - Classification Task: 3-Class Sentiment Classification (`Positive`, `Average / Neutral`, `Negative`)
  - Tech Stack: Python 3.11.9 • TensorFlow 2.22 / Keras 3.15 • scikit-learn • NLTK • Web Dashboard
- **Visual Suggestion:** Clean title layout with three circular sentiment icons (Green Happy = Positive, Amber Neutral = Average, Red Sad = Negative) and model badges (`ANN`, `CNN`, `LSTM`).
- **Speaker Notes:** Welcome to our Deep Learning project presentation on Customer Review Sentiment Analysis. In this project, we built an end-to-end NLP pipeline comparing three distinct neural architectures—ANN, CNN, and LSTM—on over 45,000 customer reviews, and deployed them into an interactive web dashboard that classifies live reviews as Positive, Average, or Negative.

---

## Slide 2: Problem Statement & Business Motivation
- **Title:** Why Automated Sentiment Analysis?
- **Subtitle:** Turning Unstructured Customer Feedback into Actionable Insights
- **On-Slide Bullet Points:**
  - **The Challenge:** Businesses receive thousands of written reviews daily across e-commerce, apps, and service platforms—manual review reading is slow, costly, and inconsistent.
  - **The Objective:** Automatically read a customer review and classify its sentiment into **Positive**, **Average (Neutral)**, or **Negative**.
  - **Why Deep Learning:** Captures non-linear feature combinations, local sentiment phrases (e.g., *"poor quality"*, *"works perfectly"*), and sequential negation context (e.g., *"not good"*).
  - **Project Goal:** Train, evaluate, and compare **ANN**, **CNN**, and **LSTM** fairly on the exact same dataset split, then deploy them in a real-time dashboard.
- **Visual Suggestion:** Simple flow diagram: `Raw Customer Review Text` → `NLP Preprocessing & Vectorization` → `Deep Learning Model (ANN / CNN / LSTM)` → `Rating: Positive / Average / Negative + Confidence %`.
- **Speaker Notes:** Manual feedback sorting cannot scale to tens of thousands of reviews. Our system automates sentiment classification into three practical business categories—Positive, Average, and Negative—while comparing three neural architectures under controlled, leakage-free conditions.

---

## Slide 3: End-to-End Project Workflow
- **Title:** System Architecture & Project Pipeline
- **Subtitle:** Modular 8-Stage Pipeline from Raw CSV to Live Dashboard
- **On-Slide Bullet Points:**
  1. **Data Inspection & Standardization:** Validate `customer-reviews.csv` and export clean 2-column dataset (`review`, `sentiment`).
  2. **Negation-Preserving Preprocessing:** Normalize text, expand contractions, remove noise while keeping negations (`not`, `never`, `no`).
  3. **Stratified Split (No Leakage):** Fixed 70% Train / 15% Validation / 15% Test split shared across all models.
  4. **Model-Specific Features:** TF-IDF vectors for ANN; padded token sequences + embeddings for CNN & LSTM.
  5. **Independent Model Training:** Train ANN, CNN, and LSTM separately with `EarlyStopping`.
  6. **Held-Out Evaluation:** Compare Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Training Time.
  7. **Saved Inference Assets:** Persist `.keras` models alongside TF-IDF vectorizer, tokenizer, and metadata.
  8. **Deployment:** CLI tool (`main.py`), demonstration notebook, and interactive Web Dashboard (`app.py`).
- **Visual Suggestion:** Horizontal 8-step pipeline chevron or flowchart.
- **Speaker Notes:** Every stage of our pipeline is modularized inside `src/` so the exact same cleaning rules and fitted feature transformers used during training are reused during testing, CLI inference, and live web dashboard predictions.

---

## Slide 4: Dataset Overview & Exploratory Analysis
- **Title:** Dataset Profile (`customer-reviews.csv`)
- **Subtitle:** 45,647 Balanced English Customer Reviews Across 3 Sentiment Classes
- **On-Slide Key Metrics Table:**

| Property | Observed Value |
| --- | --- |
| Total Reviews | **45,647** (100% English) |
| Missing / Empty / Duplicate Reviews | **0** missing, **0** empty, **0** duplicates |
| Positive Reviews | **18,773** (`41.13%`) |
| Negative Reviews | **13,787** (`30.20%`) |
| Neutral (Average) Reviews | **13,087** (`28.67%`) |
| Review Word Length | Min: **5** • Mean: **20.04** • Median: **19** • 99th pct: **37** • Max: **52** |
| Special Patterns | **14,625** rows with contractions (`don't`, `wasn't`); **14,543** rows with emojis |

- **Visual Suggestion:** Two side-by-side charts: (1) Bar chart of class distribution (Positive 41.13%, Negative 30.20%, Average/Neutral 28.67%) and (2) Histogram of word counts (peaking around 19–20 words, max 52).
- **Speaker Notes:** Before modeling, we audited all 45,647 reviews. Data quality was clean with zero missing or duplicate texts, and all three classes are well represented—justifying 3-class classification instead of forcing binary labels. Checking word length revealed a max of 52 words, guiding our sequence length choice of 64 tokens so zero reviews are truncated.

---

## Slide 5: Text Preprocessing & Negation Preservation
- **Title:** Cleaning Text Without Losing Sentiment Meaning
- **Subtitle:** Why Preserving Negations (`not`, `never`, `no`) Is Critical
- **On-Slide Bullet Points:**
  - **Normalization & Noise Removal (`src/preprocessing.py`):**
    - Lowercase text, standardize apostrophes, strip HTML tags and URLs.
    - Remove punctuation, symbols, and non-ASCII emojis so models learn from genuine word semantics.
  - **Contraction Expansion Before Punctuation Stripping:**
    - Converts `"don't"` → `"do not"`, `"wasn't"` → `"was not"`, `"can't"` → `"can not"` so negations are never lost.
  - **Negation-Safe Stopword Filtering:**
    - Standard NLTK English stopwords (`198` words) are filtered, **except** an explicit negation/contrast whitelist: `not`, `never`, `no`, `nor`, `neither`, `cannot`, `without`, `but`, `however`, `although`, `though`, `yet`.
  - **Verification on Full Dataset:**
    - `0` empty records after cleaning; **`8,341`** reviews preserved `"not"` and **`1,392`** preserved `"never"`.
- **On-Slide Example Box:**
  - Raw: `"<p>This product is NOT good at all! Never buying again.</p>"`
  - Cleaned: `"product not good never buying"`
- **Speaker Notes:** A common NLP mistake is removing all standard stopwords blindly—which strips `"not"` from `"not good"` and flips negative reviews into `"good"`. By expanding contractions first and excluding negation and contrast words from stopword removal, we preserve true sentiment polarity across all models.

---

## Slide 6: Common Data Split & Feature Representation
- **Title:** Fair Comparison & Zero Data Leakage
- **Subtitle:** Shared Stratified Split + Tailored Inputs per Architecture
- **On-Slide Bullet Points:**
  - **Single Stratified Split (`random_state=42`):**
    - **Train:** `31,952` (`70%`) — `9,650` negative / `9,161` neutral / `13,141` positive
    - **Validation:** `6,847` (`15%`) — `2,068` negative / `1,963` neutral / `2,816` positive
    - **Test (Held-Out):** `6,848` (`15%`) — `2,069` negative / `1,963` neutral / `2,816` positive
  - **Zero Data Leakage Rule:** Both the TF-IDF vectorizer and Keras `Tokenizer` were fitted **strictly on the training split**, then applied to validation and test sets.
  - **ANN Input (TF-IDF):** `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)` → fixed `(N, 5000)` `float32` matrix.
  - **CNN & LSTM Input (Token Sequences):** `Tokenizer(oov_token="<OOV>")` (`vocab_size=759`) + post-padded integer sequences (`max_len=64`).
- **Visual Suggestion:** Split diagram showing 70/15/15 split feeding into two feature branches: TF-IDF (ANN) and Token IDs + Embedding (CNN & LSTM).
- **Speaker Notes:** Fitting TF-IDF or a vocabulary on the whole dataset leaks test-set word statistics into training. We prevented this completely by fitting transformers only on the 31,952 training reviews and sharing the exact same test indices across all three models.

---

## Slide 7: Selected Deep Learning Architectures
- **Title:** Model Architectures: ANN • CNN • LSTM
- **Subtitle:** Three Complementary Neural Approaches to Text Classification
- **On-Slide Comparison Table:**

| Model | Input & Representation | Core Layers | Output Head | Trainable Params |
| --- | --- | --- | --- | --- |
| **ANN** (`ANN_Sentiment`) | TF-IDF `(5000,)` | `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(64, ReLU)` → `Dropout(0.3)` | `Dense(3, Softmax)` | **648,579** (`2.47 MB`) |
| **CNN** (`CNN_Sentiment`) | Token IDs `(64,)` | `Embedding(759, 128)` → `Conv1D(128, k=5, ReLU)` → `GlobalMaxPool1D` → `Dense(64)` → `Dropout(0.3)` | `Dense(3, Softmax)` | **187,651** (`733 KB`) |
| **LSTM** (`LSTM_Sentiment`) | Token IDs `(64,)` | `Embedding(759, 128, mask_zero=True)` → `LSTM(64, dropout=0.2)` → `Dense(64)` → `Dropout(0.3)` | `Dense(3, Softmax)` | **150,915** (`590 KB`) |

- **Key Architecture Takeaway:**
  - **ANN** learns weighted n-gram combinations globally (bag-of-ngrams).
  - **CNN** slides 5-word convolution filters to detect key local phrases anywhere in a review.
  - **LSTM** processes words sequentially using memory gates while `mask_zero=True` skips padding zeros.
- **Speaker Notes:** Each model illustrates a distinct deep learning paradigm in NLP: dense feed-forward networks over TF-IDF features (ANN), spatial/local 1D phrase detectors over embeddings (CNN), and gated recurrent sequence modeling (LSTM).

---

## Slide 8: Why Not Other Algorithms? (Algorithm Selection Rationale)
- **Title:** Why ANN, CNN & LSTM — And Why Not Other Algorithms?
- **Subtitle:** Justification Against Classical ML, Alternative RNNs, and Heavy Transformers
- **On-Slide Comparison Table:**

| Algorithm Family | Examples | Why Not Used in This Project | How Our Choice Addresses It |
| --- | --- | --- | --- |
| **Classical Machine Learning** | Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost | Operate on static hand-crafted features without learned dense word embeddings or hierarchical neural representations; do not satisfy the deep learning architecture comparison objective. | **ANN** provides the fast TF-IDF baseline inside the neural framework, while **CNN & LSTM** learn task-specific word embeddings end-to-end. |
| **Vanilla RNN** | `SimpleRNN` | Suffers from vanishing gradients over multi-clause reviews and struggles to retain early negation cues across a sentence. | **LSTM** uses forget, input, and output gates plus a cell state to preserve long-range context reliably. |
| **GRU** | `GRU` | Belongs to the same gated recurrent family as LSTM with near-identical behavior; adding both would duplicate sequence modeling without adding architectural diversity. | **LSTM** cleanly covers gated recurrent sequence learning alongside feed-forward (ANN) and convolutional (CNN) paradigms. |
| **Pretrained Transformers / LLMs** | BERT, RoBERTa, DistilBERT, GPT | Require 66M–110M+ parameters, heavy GPU/VRAM resources, high inference latency, and large model downloads (~250MB–500MB+ each); excessive complexity for ~20-word CPU-trained reviews. | Our models use only **150K–648K parameters**, train in **13–44s on CPU**, and already reach **100% test accuracy** with sub-50ms live dashboard latency. |
| **Hybrid / Stacked Deep Models** | BiLSTM-CNN, Stacked Multi-Layer LSTM | Combine multiple architectures into one black box, making it harder to isolate and explain how each core architecture performs independently during evaluation. | Training **ANN, CNN, and LSTM separately** gives a clean, apples-to-apples comparison on the exact same test split. |

- **Speaker Notes:** A frequent viva question is why we didn't use Naive Bayes, SVM, SimpleRNN, GRU, or BERT. Classical ML lacks learned neural embeddings; SimpleRNN suffers from vanishing gradients; GRU overlaps directly with LSTM; and Transformers like BERT add tens of millions of parameters and GPU overhead when our lightweight 150K–648K parameter models already achieve 100% test accuracy in seconds on CPU.

---

## Slide 9: Engineering Challenge Solved & Training Configuration
- **Title:** Training Setup & Key Debugging Insight
- **Subtitle:** Fixing LSTM Padding Washout with `mask_zero=True`
- **On-Slide Bullet Points:**
  - **Training Hyperparameters:**
    - Optimizer: `Adam (lr=1e-3)` • Loss: `sparse_categorical_crossentropy` • Batch Size: `64`
    - Regularization: `Dropout` + `EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=3, restore_best_weights=True)`
  - **Critical Discovery During Training:**
    - **Before masking:** Post-padded sequences (`max_len=64`) leave ~45 trailing `0`s after ~19-word reviews. Without masking, `LSTM(64)` read 45 zeros at the end, forgot the review text, and plateaued at **`41.13%`** (majority-class guessing).
    - **After adding `mask_zero=True`:** LSTM skipped all padding timesteps and converged from `41.13%` to **`100.00%`** validation accuracy in just **4 epochs**!
- **Visual Suggestion:** Embed `results/accuracy.png` and `results/loss.png` (showing rapid convergence in 4–5 epochs with zero overfitting).
- **Speaker Notes:** One of the most valuable real findings in this project was diagnosing why LSTM initially plateaued at 41.13%. Because reviews average 20 words inside a 64-token buffer, trailing padding zeros diluted the LSTM's final hidden state. Enabling `mask_zero=True` on the embedding layer immediately resolved this and brought LSTM to 100% accuracy.

---

## Slide 10: Model Evaluation & Quantitative Comparison
- **Title:** Held-Out Test Set Results (`6,848` Unseen Reviews)
- **Subtitle:** Measured Performance Across All Three Models on the Exact Same Test Split
- **On-Slide Results Table:**

| Model | Accuracy | Precision | Recall | F1-Score | Epochs | Training Time (s) | Model Size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **ANN** *(Fastest)* | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 5 | **12.91 s** | 7.45 MB |
| **CNN** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 4 | **21.17 s** | 2.18 MB |
| **LSTM** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 4 | **43.73 s** | 1.76 MB |

- **Model Selection Insight:**
  - All three models achieved zero misclassifications (`2069` Negative, `1963` Neutral/Average, `2816` Positive) on the held-out test set due to the structured `758`-token training vocabulary.
  - **Best Practical Choice on This Dataset:** **ANN** delivers identical `1.0000` test metrics with the **fastest training time (`12.91s`)**—3.4× faster than LSTM.
  - **Best Structural Choice for Complex Unseen Text:** **CNN / LSTM** generalize better when word order or local multi-word phrases vary outside TF-IDF n-grams.
- **Visual Suggestion:** Embed `results/confusion_matrix.png` (three clean diagonal heatmaps).
- **Speaker Notes:** On the same 6,848 held-out test reviews, every model achieved 100% accuracy, precision, recall, and F1-score. Rather than assuming one model is better, we selected ANN as the default engine based on measured training speed (12.91s vs. 21.17s for CNN and 43.73s for LSTM), while keeping CNN and LSTM available for comparison.

---

## Slide 11: Interactive Sentiment Analytics Dashboard
- **Title:** Full-Stack Frontend Dashboard (`app.py` + `frontend/`)
- **Subtitle:** Real-Time Review Classification & Visual Analytics
- **On-Slide Bullet Points:**
  - **Backend (`app.py`):** Thread-safe Python `ThreadingHTTPServer` loading all three `.keras` models, TF-IDF vectorizer, and tokenizer once at startup for fast millisecond predictions.
  - **Live Review Analyzer:** Type any customer review, pick `ANN`, `CNN`, `LSTM`, or `Compare All 3 Models`, and get an immediate rating:
    - **Positive** (Green Smiley) • **Average** (Amber Neutral Smiley) • **Negative** (Red Sad Smiley)
  - **Rich Visual Feedback:**
    - Top summary banner with total analyzed counter, sentiment percentages, and `View All` modal inspection.
    - Per-class confidence progress bars + preprocessed token preview.
    - Three breakdown cards (**Positive**, **Average**, **Negative**) + toggleable **Dataset Baseline (`45,647` reviews)** vs. **Live Session** trend chart.
- **Visual Suggestion:** Screenshot or mockup of the live dashboard at `http://127.0.0.1:8000` (purple summary header, green/amber/red smiley icons, 3 breakdown cards, bottom line chart).
- **Speaker Notes:** Beyond scripts and notebooks, we built a complete web dashboard matching an analytics report layout. Typing a review invokes `/api/predict`, runs our exact training preprocessing pipeline, and updates the summary cards, breakdown tables, and live-vs-baseline trend chart in real time.

---

## Slide 12: Live Inference Verification (CLI & Dashboard)
- **Title:** Real-Time Prediction Verification
- **Subtitle:** Tested Across All Three Models on Positive, Average, Negative & Negation Reviews
- **On-Slide Demo Table (Actual Measured Outputs):**

| Input Customer Review | Preprocessed Tokens | ANN | CNN | LSTM |
| --- | --- | --- | --- | --- |
| *"This product is excellent and works perfectly."* | `product excellent works perfectly` | **Positive** (`99.93%`) | **Positive** (`99.50%`) | **Positive** (`97.17%`) |
| *"It is an average product for the price."* | `average product price` | **Average** (`99.67%`) | **Average** (`99.98%`) | **Average** (`99.85%`) |
| *"Very poor quality. I am disappointed."* | `poor quality disappointed` | **Negative** (`100.00%`) | **Negative** (`100.00%`) | **Negative** (`99.97%`) |
| *"Not good at all, I would never buy this again."* | `not good would never buy` | **Negative** (`100.00%`) | **Negative** (`100.00%`) | **Negative** (`100.00%`) |

- **Key Highlight:** Notice row 4—because `"not"` and `"never"` were preserved during preprocessing, all three models classify *"Not good at all, I would never buy this again"* as **Negative with 100.00% confidence**.
- **Speaker Notes:** Here are actual live outputs returned by both `main.py` and our `/api/predict` dashboard endpoint. All three models agree with 97–100% confidence across Positive, Average, Negative, and negation-heavy reviews.

---

## Slide 13: Limitations & Future Scope
- **Title:** Honest Limitations & Future Enhancements
- **Subtitle:** Understanding Real-World Deployment Boundaries
- **On-Slide Two-Column Content:**
  - **Current Limitations:**
    - **Compact / Template Vocabulary (`758` training tokens):** Out-of-domain real-world slang or rare words map to `<OOV>` in CNN/LSTM or zero-weight in TF-IDF.
    - **Sarcasm & Contradictory Text:** Irony (e.g., *"Great job breaking on day one"*) can confuse surface-level word patterns.
    - **Spelling Variations:** Typos observed in reviews (e.g., `uncomfertable`, `quailty`) create fragmented tokens without spell correction.
    - **Emoji Stripping:** Removing non-ASCII characters ignores standalone emoji signals (`👍`, `😡`) when text is very short.
  - **Future Improvements:**
    - Integrate pretrained word embeddings (**GloVe / FastText**) or subword tokenization to handle typos and rare words.
    - Map sentiment-bearing emojis to text tokens before cleaning (e.g., `👍` → `thumbsup`).
    - Expand training data with diverse real-world e-commerce reviews and deploy a lightweight Transformer (`DistilBERT`) if GPU inference becomes available.
- **Speaker Notes:** A strong engineering project acknowledges its boundaries. While our models achieve 100% on the 6,848-sample test split, real-world open-domain reviews introduce slang, typos, sarcasm, and emojis—giving clear, practical directions for future iterations.

---

## Slide 14: Conclusion & Summary
- **Title:** Project Summary & Key Deliverables
- **Subtitle:** Complete, Reproducible NLP Deep Learning System
- **On-Slide Bullet Points:**
  - **Delivered Full Pipeline:** Clean dataset prep (`src/dataset.py`), negation-safe cleaning (`src/preprocessing.py`), leakage-free features (`src/features.py`), 3 trained Keras models (`src/models.py`, `src/train.py`), evaluation charts (`src/evaluate.py`), CLI (`main.py`), Jupyter notebook (`notebooks/sentiment_analysis.ipynb`), and Web Dashboard (`app.py`).
  - **Validated Fairly:** Identical `31,952 / 6,847 / 6,848` stratified split across ANN, CNN, and LSTM—achieving **100% test accuracy** across all three, with **ANN fastest at 12.91s**.
  - **Ready for Live Demo:** Users can enter any review in the web dashboard and immediately see **Positive**, **Average**, or **Negative** ratings with confidence scores and live analytics.
- **Speaker Notes:** Thank you. To summarize, we built a reproducible, well-tested sentiment analysis system comparing ANN, CNN, and LSTM without data leakage, backed by evaluation plots, a walkthrough notebook, and a live web dashboard. We are happy to demonstrate live review predictions and answer questions.
