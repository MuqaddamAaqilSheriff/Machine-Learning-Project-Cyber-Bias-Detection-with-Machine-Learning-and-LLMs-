# Machine-Learning-Project-Cyber-Bias-Detection-with-Machine-Learning-and-LLMs-
**Can we predict whether a person will download a suspicious file, a sign of cyber cognitive bias?**

This project uses data from a cybersecurity download experiment with 86 participants. Each person saw a warning early, mid-way or late. A logistic regression model then estimates their probability of downloading the file.

## 🔑 Key findings

- **Warning timing matters.** People warned early had about **4.7 times the odds** of downloading the file compared with people warned mid-way (p = 0.018).
- **Mid-way warnings had the lowest download rate:** 16%, compared with 43% for early and 30% for late.
- **The classifier found half of the downloaders** in the test group, with a ROC-AUC of 0.72. Its accuracy (71%) only matched always predicting "no download".

## 📁 Contents

| File | Description |
|---|---|
| `Logistic_Regression_Classifier.ipynb` | Data preparation, exploration, model fitting, evaluation and prediction for a new person |

## 📊 Data

The notebook reads a CSV file named `All_Exp_.csv`, with one row per participant. It uses these columns:

| Column | Meaning |
|---|---|
| `ci_scf_file_download_early` | Download result for people warned early (1 = downloaded, 0 = did not) |
| `ci_scf_file_download_mid` | Download result for people warned mid-way |
| `ci_scf_file_download_late` | Download result for people warned late |
| `PracticalExpScore` | Practical experience score |
| `ADMC_SCS_Reverse.Score` | Decision-making style score |
| `ci_scf_file_download_timer` | Decision time in seconds |

Each participant has a value in only one of the three download columns.

## ⚙️ Method

```mermaid
flowchart LR
    A["Experiment data<br/>86 people"] --> B["Clean data and<br/>compute z-scores"]
    B --> C["Fit on all 86<br/>Odds ratios"]
    B --> D["Stratified split"]
    D --> E["Train<br/>51 people"]
    D --> F["Test<br/>35 people"]
    E --> G["Classifier"]
    G --> H["Compare with<br/>baseline"]
    F --> H
```

The baseline always predicts "no download".

## 📈 Results

Overall, 25 of 86 participants (29%) downloaded the file.

| Warning timing | Participants | Downloaded | Rate |
|---|---|---|---|
| Early | 28 | 12 | 43% |
| Mid | 31 | 5 | 16% |
| Late | 27 | 8 | 30% |

### Odds ratios (all 86 participants)

| Predictor | Odds ratio | 95% CI | p |
|---|---|---|---|
| Early vs mid warning | 4.71 | 1.30 to 17.04 | 0.018 |
| Late vs mid warning | 2.40 | 0.65 to 8.86 | 0.190 |
| Practical experience (+1 SD) | 1.71 | 0.99 to 2.95 | 0.057 |
| Decision-making style (+1 SD) | 1.07 | 0.63 to 1.81 | 0.814 |
| Decision time (+1 SD) | 0.75 | 0.41 to 1.36 | 0.344 |

Early versus mid warning timing was the only statistically significant effect (p < 0.05). People warned early had about 4.7 times the odds of downloading compared with people warned mid-way.

### Classifier performance (35 held-out participants)

| Metric | Always "no download" | Classifier |
|---|---|---|
| Accuracy | 0.714 | 0.714 |
| Balanced accuracy | 0.500 | 0.650 |
| Precision | n/a | 0.500 |
| Recall | 0.000 | 0.500 |
| F1 | 0.000 | 0.500 |
| Specificity | 1.000 | 0.800 |
| ROC-AUC | 0.500 | 0.720 |
| Cohen's kappa | 0.000 | 0.300 |

The classifier matches the baseline on accuracy, but it identifies half of the people who downloaded the file. The baseline identifies none.

## 🚀 Run the notebook

### Google Colab

Open the notebook in Colab, run the cells in order and choose your CSV file when asked.

### On your computer

```bash
pip install notebook numpy pandas matplotlib scikit-learn statsmodels
jupyter notebook Logistic_Regression_Classifier.ipynb
```

Put `All_Exp_.csv` in the same folder as the notebook. The filename must match exactly.

## ⚠️ Limitations

- The sample is small, so the odds ratios have wide confidence intervals.
- The test results come from one split with 35 people, only 10 of whom downloaded the file. A different split could give noticeably different scores.
- The z-scores use averages from all 86 people, including the test group, so a small amount of test information reaches the training step.
- The model is a research example and should not be used to make decisions about individuals.
