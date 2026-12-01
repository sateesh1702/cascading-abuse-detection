# Multi-Stage Cascading Abuse Detection System for Trust & Safety

A production-oriented machine learning moderation pipeline designed to detect and triage toxic user-generated content at scale using the **Jigsaw Toxic Comment Classification Challenge** dataset (\~159,000 comments).

Rather than relying on a single expensive neural network or rigid keyword blocklists, this project implements a **three-layer model cascade** paired with **precision-recall threshold calibration** and a **sliding-window overflow router** (`HUMAN_REVIEW_OVERFLOW`) to balance automated enforcement precision, human moderator capacity (`8%` cap), and GPU compute efficiency.

## System Architecture

Incoming comments pass through an escalating filter funnel so clearly benign or blatantly abusive traffic is resolved on CPU before invoking GPU inference:

```
Incoming Comment
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ Layer 1: Deterministic Heuristics (CPU | < 1 ms)            │
│ • Unicode NFKC & zero-width character stripping             │
│ • Alphanumeric leetspeak decoding (e.g., h4t3 -> hate)      │
│ • Word-boundary policy rules & uppercase spam checks        │
└──────┬───────────────────────────────────────────────┬──────┘
       │ Match (Score = 1.0)                           │ No Match
       ▼                                               ▼
  [AUTO_BLOCK]         ┌─────────────────────────────────────────────────────────────┐
                       │ Layer 2: TF-IDF + Logistic Regression (CPU | ~1–3 ms)       │
                       │ • 50K word (1,2) n-grams with sublinear TF scaling          │
                       │ • Class-balanced linear classifier                          │
                       └──────┬────────────────────────┬──────────────────────┬──────┘
                              │ Prob < 0.20            │ 0.20 <= Prob < 0.90  │ Prob >= 0.90
                              ▼                        ▼                      ▼
                           [ALLOW]       ┌──────────────────────────┐    [AUTO_BLOCK]
                                         │ Layer 3: DistilBERT      │
                                         │ (GPU | ~15–40 ms)        │
                                         │ • Contextual self-attn   │
                                         └────────────┬─────────────┘
                                                      │
                                                      ▼
                                     ┌─────────────────────────────────┐
                                     │ Dynamic Overflow Router         │
                                     │ • >= T_high  -> AUTO_BLOCK      │
                                     │ • T_floor..T_high (<=8% cap)    │
                                     │              -> HUMAN_REVIEW    │
                                     │ • Excess >8% -> REVIEW_OVERFLOW │
                                     │ • < T_floor  -> ALLOW           │
                                     └─────────────────────────────────┘

```

### Layer Breakdown

| Layer | Model / Technique | Hardware | Primary Role | 
| ----- | ----- | ----- | ----- | 
| **Layer 1** | Regex, Unicode NFKC, Leetspeak Normalization, Policy Blocklist | CPU | Instant removal of zero-tolerance terms and obfuscated spam | 
| **Layer 2** | TF-IDF (1–2 n-grams) + Balanced Logistic Regression | CPU | High-throughput filtering of clearly benign and clearly toxic comments | 
| **Layer 3** | Fine-Tuned `distilbert-base-uncased` + Softmax | GPU | Contextual disambiguation of sarcasm, negation, and subtle harassment | 

## Validation Performance & Compute Efficiency

Evaluated on the stratified 20% Jigsaw validation split ($N \approx 31,915$ comments, \~10% positive toxicity prevalence):

> **Note:** Replace the `[X]` placeholders below with the exact printed outputs from your `evaluate_cascade_on_val()` notebook cell.

| Metric | Value | Operational Meaning | 
| ----- | ----- | ----- | 
| **Overall ROC-AUC** | `[0.9266]` | Discrimination across all classification thresholds | 
| **Overall PR-AUC** | `[0.6664]` | Precision-recall ranking quality on imbalanced (\~10%) toxic data | 
| **Auto-Block Precision (**$T_{\text{high}}$**)** | `[85.00%]` | Minimizes wrongful bans on innocent user speech (`>=95%` target) | 
| **Total Abuse Recall (**$T_{\text{high}} + \text{Review}$**)** | `[98.36%]` | Total toxicity caught across automated blocks and human review | 
| **Traffic Filtered on CPU (Layers 1 & 2)** | `[~85.00%]` | Avoids expensive GPU forward passes on unambiguous traffic | 

### Evaluation Curves & Confusion Matrix

## Key Trust & Safety Engineering Features

1. **Adversarial Text Normalization (`normalize_text`)**: Collapses decorative homoglyph fonts via Unicode `NFKC`, strips invisible zero-width joiners/spaces, and decodes leetspeak substitutions inside alphabetic words while leaving standalone numbers untouched.

2. **Precision-Recall Operational Calibration**: Replaces arbitrary `0.50` probability cutoffs with two operational thresholds:

   * $T_{\text{high}}$ **(Auto-Block):** Lowest threshold achieving $\ge 95\%$ precision to protect user trust and reduce appeal overhead.

   * $T_{\text{low}}$ **/** $T_{\text{floor}}$ **(Human Review):** Aligns review volume with human moderator capacity (`8%` queue cap).

3. **Spike-Protected Overflow Routing (`route_with_overflow`)**: Tracks incoming scores in a 2,000-comment sliding window (`collections.deque`). When borderline traffic exceeds the `8%` human moderator capacity cap during a coordinated raid or viral event, comments above `T_floor = 0.45` spill into `HUMAN_REVIEW_OVERFLOW` (sorted highest-risk-first) instead of leaking silently into `ALLOW`.

## Repository Structure

```
├── README.md                          # Project architecture, methodology, and validation summary
├── cascading_abuse_detection.ipynb    # End-to-end training, evaluation, and spike routing notebook
├── cascade_evaluation_charts.png      # ROC, Precision-Recall, and Confusion Matrix plots
└── requirements.txt                   # Python dependencies

```

## Quickstart

1. **Clone the repository and install dependencies:**

   ```
   git clone https://github.com/<your-username>/cascading-abuse-detection.git
   cd cascading-abuse-detection
   pip install -r requirements.txt
   
   ```

2. **Run the notebook:**
   Open `cascading_abuse_detection.ipynb` in Jupyter or Google Colab (with a T4 GPU enabled for Layer 3 fine-tuning) and execute all cells sequentially.

## Known Tradeoffs & Future Roadmap

* **Subgroup Fairness & Unintended Bias Auditing:** Audit False Positive Rate (FPR) disparities and BPSN/BNSP AUC across demographic identity subgroups using the *Jigsaw Unintended Bias* dataset, applying sample reweighting to reduce false flags on benign identity mentions.

* **Multi-Label Severity Routing:** Extend DistilBERT from binary classification to all 6 Jigsaw toxicity categories (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) to enforce stricter SLA routing for physical threats and hate speech.

* **Post-Hoc Probability Calibration:** Wrap Layer 2 in `CalibratedClassifierCV` (Isotonic Regression) to correct probability inflation introduced by `class_weight="balanced"`.

* **Hybrid Word + Character N-Grams:** Combine word `(1, 2)` n-grams with character-boundary `(3, 5)` n-grams (`analyzer="char_wb"`) in Layer 2 to catch elongated words and novel typos on CPU.