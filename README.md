
# 🤖 AI-Generated Text Detection: RNNs vs. Transformers (HC3 Benchmark)


[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-NLP-purple)]()
[![Models](https://img.shields.io/badge/Models-RNN%20%7C%20LSTM%20%7C%20BERT%20%7C%20RoBERTa-blue)]()
[![Dataset](https://img.shields.io/badge/Dataset-HC3%20(English)-yellow)]()

## 📌 Overview
A reproducible **binary classification system** designed to distinguish **Human-written text (0)** from **AI-generated text (1)**. This project delivers a controlled comparison between recurrent models trained from scratch (**RNN, LSTM**) and pretrained Transformer encoders (**BERT, RoBERTa**), investigating the impact of **text preprocessing, fine-tuning, and classifier head design**.

---

## 📊 Dataset & Preparation
- **Dataset:** English **HC3 (Human ChatGPT Comparison Corpus)** — [Hugging Face](https://huggingface.co/datasets/Hello-SimpleAI/HC3)
- **Data Curation:**
  - Paired **1 non-empty Human answer (label `0`)** and **1 ChatGPT answer (label `1`)** per eligible question.
  - Class balance and text-length distribution analysis.
- **Leak-Free Splitting:**
  - Grouped **by question** into **70% Train / 10% Validation / 20% Test** (stratified by source where feasible) to prevent duplicate questions/answers from leaking across splits.
  - Fixed random seeds with saved split IDs.
- **Dual Text Variants:**
  - **Raw Text:** Original unmodified text.
  - **Preprocessed Text:** Lowercased, punctuation & stop-words removed, and lemmatized (e.g., via NLTK).
- **Tokenization:**
  - Vocabulary for RNN/LSTM built **strictly from training data**.
  - Pretrained tokenizers with padding, truncation, and attention masks for BERT/RoBERTa.

---

## 🧠 Models & Architecture Scope
1. **Recurrent Models (From Scratch):**
   - Separate **RNN** and **LSTM** classifiers built with trainable embeddings, recurrent layers, and a binary classification head.
2. **Pretrained Transformers:**
   - **BERT-base** and **RoBERTa-base** using the **768-dimensional first-token representation**.
   - **Required Classification Head:**
     $$768 \rightarrow 512 \rightarrow 256 \rightarrow 128 \rightarrow 64 \rightarrow 1$$
   - Trained with **Binary Cross-Entropy** and **Adam**, outputting **Sigmoid probabilities** at inference.
   - Two-stage training: **Frozen Encoder** (head only) followed by selective **Layer Fine-Tuning**.

---

## 🔬 Experimental Setup
- **Controlled Comparisons:**
  - All 4 architectures trained on both **Raw** and **Preprocessed** text.
  - Transformers: *Frozen Encoder* vs. *Fine-Tuning*.
  - Classifier Heads: Required MLP head vs. at least **1 alternative head configuration** (for BERT & RoBERTa).
- **Hyperparameter Tuning:** At least **2 learning rates** and **1 additional hyperparameter** (e.g., dropout, hidden size, or batch size) tuned on validation data only.
- **Style-Cue Analysis:** Explicit discussion on how preprocessing removes writing-style cues, punctuation, and contextual signals.

---

## 📈 Evaluation & Error Analysis
- Best raw and preprocessed versions of all 4 models evaluated on the **untouched test set** with **AI text as the positive class**.
- **Metrics Reported:** Accuracy, Precision, Recall, Specificity, F1-Score, Inference Time, Classification Threshold, and Confusion Matrices.
- **Diagnostics:**
  - Training/validation curves and *Best Validation Accuracy vs. Learning Rate*.
  - Cross-comparisons: `RNN vs. LSTM`, `BERT vs. RoBERTa`, `Recurrent vs. Transformer`, preprocessing, fine-tuning, and heads.
  - Error analysis across topics & text lengths (False Positives, False Negatives, and generalization limits from HC3 to newer LLMs).
- **Ready-to-Use Inference:** A Python inference function that loads a saved checkpoint + matching vocabulary/tokenizer to return the predicted class and AI probability. *(Note: Predictions are probabilistic and not proof of authorship.)*

---

## 📦 Deliverables
- Python Notebooks for data preparation, training, experiments, evaluation, and inference.
- Saved checkpoints (or links), vocabulary/tokenizer files, experiment logs, and generated plots.
- Comprehensive **PDF Technical Report** and reproducible dependency/execution instructions.
```[cite: 16, 17]
