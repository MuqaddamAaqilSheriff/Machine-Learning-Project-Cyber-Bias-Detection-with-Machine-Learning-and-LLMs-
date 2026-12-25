# Cyber Bias Detection with Machine Learning

[Open the notebook in Google Colab](https://colab.research.google.com/github/MuqaddamAaqilSheriff/Machine-Learning-Project-Cyber-Bias-Detection-with-Machine-Learning-and-LLMs-/blob/main/Logistic_Regression_Classifier.ipynb)

**Can we predict whether a person downloads a suspicious file, a sign of cyber cognitive bias?**

This project uses a cybersecurity download experiment with 86 participants. Each person saw a warning at one time only: early, mid or late. A logistic regression classifier predicts whether they downloaded the file from four things:

- when they saw the warning
- their decision-making style
- their practical experience
- how long they took to decide

**Label:** 1 = downloaded the file, 0 = did not.

## Key findings

- People warned early had about 4.7 times the odds of downloading compared with people warned mid-way (p = 0.018).
- Mid-way warnings had the lowest download rate: 16%, compared with 43% for early and 30% for late.
- On 35 held-out people, the classifier caught half of the downloaders, with a balanced accuracy of 0.65 against a baseline of 0.50.
- Its plain accuracy (71%) was the same as always predicting "no download".

## Contents

| File | Description |
|---|---|
| `Logistic_Regression_Classifier.ipynb` | Loads and explores the data, fits and tests the classifier, and predicts a new person |

## Languages and tools

| Area | Used in this project |
|---|---|
| Language | Python |
| Notebook | Jupyter, Google Colab |
| Data handling | pandas, NumPy |
| Modeling | statsmodels (logistic regression), scikit-learn (train/test split and metrics) |
| Charts | Matplotlib |

## Data

The notebook reads `All_Exp_.csv`, with one row per participant.

| Column | Meaning |
|---|---|
| `ci_scf_file_download_early` | Download result for people warned early (1 = downloaded, 0 = did not) |
| `ci_scf_file_download_mid` | Download result for people warned mid-way |
| `ci_scf_file_download_late` | Download result for people warned late |
| `ADMC_SCS_Reverse.Score` | Decision-making style score |
| `PracticalExpScore` | Practical experience score |
| `ci_scf_file_download_timer` | Decision time in seconds |

Only one of the early, mid and late columns is filled in for each person.

## Method

1. Work out each person's warning timing and download result.
2. Convert practical experience, decision-making style and decision time to z-scores.
3. Explore the data with download rates, entropy and information gain.
4. Fit a logistic regression on all 86 people and report odds ratios.
5. Refit on 51 people (60%) and test on the other 35 (40%), using a stratified split.
6. Predict "download" when the probability is 0.5 or higher.
7. Compare the classifier with a baseline that always predicts "no download".

## Results

Overall, 25 of 86 participants (29%) downloaded the file. The median decision time was 42.5 seconds.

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

Early versus mid warning timing was the only statistically significant effect (p < 0.05).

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

### Example prediction

For a person warned late, with a practical experience score of 0.4, a decision-making style score of 2.3 and a decision time of 100 seconds, the model gives a 10% chance of downloading. The prediction is 0 (will not download).

## Run the notebook

**In Google Colab:** open the notebook, run the cells in order and choose the CSV file when asked.

**On your computer:** put `All_Exp_.csv` in the same folder as the notebook, then run:

```bash
pip install notebook numpy pandas matplotlib scikit-learn statsmodels
jupyter notebook Logistic_Regression_Classifier.ipynb
```

## Limitations

- The sample is small, so the odds ratios have wide confidence intervals.
- The test results come from one split with 35 people, only 10 of whom downloaded the file. A different split could give noticeably different scores.
- The model is a research example and should not be used to make decisions about individuals.
