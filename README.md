# Telco Customer Churn Prediction

Predicting which telecom customers are likely to leave, and explaining why, using scikit-learn, XGBoost and SHAP.

This is a learning project. The full analysis is in [telco_churn.ipynb](telco_churn.ipynb).

## Problem

When a customer leaves (churns), the company loses their future payments. If likely churners can be spotted early, the company can contact them with a retention offer.

The useful question is not only "how accurate is the model?" but "how many of the real churners does it catch, and how many false alarms does it raise?"

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.

- 7,043 customers, one row each
- Contract, services, payment method, tenure and charges (in USD)
- About 26.5% of customers churned, so the classes are imbalanced

## What the data shows

| Group | Churn rate |
|---|---|
| Month-to-month contract | about 43% |
| One-year contract | about 11% |
| Two-year contract | about 3% |
| Fiber optic internet | about 42% |
| DSL internet | about 19% |
| Electronic check payment | about 45% |

Churn is also concentrated in the first few months, and churners tend to have higher monthly charges.

## Approach

1. **Cleaning.** `TotalCharges` had 11 blank values, all for customers with tenure 0, so they were set to 0. `customerID` was dropped, "No internet service" and "No phone service" were merged into "No", and `SeniorCitizen` was treated as a category.
2. **Split.** 80/20 train/test split, stratified on churn, `random_state=42`.
3. **Preprocessing.** `StandardScaler` for numeric columns and `OneHotEncoder` for categorical columns, inside a scikit-learn `Pipeline` so that they are fitted on the training data only.
4. **Models.** Logistic regression, random forest and XGBoost.
5. **Explanation.** SHAP values for the chosen model.
6. **Threshold.** Compared several cut-offs instead of accepting the default of 0.5.

## Results

The test set has 1,409 customers, 374 of whom churned. Predicting "no churn" for everyone would score 73.5% accuracy while catching nobody, so accuracy alone is misleading here.

All models below use the default 0.5 threshold. Recall and precision are for the churn class.

| Model | Accuracy | Recall | Precision | Churners caught | False alarms |
|---|---|---|---|---|---|
| Logistic regression, no class weights* | 0.804 | 0.56 | 0.65 | 208 | 110 |
| Logistic regression, balanced | 0.739 | 0.79 | 0.51 | 294 | 288 |
| Random forest, balanced, fully grown trees | 0.784 | 0.48 | 0.62 | 179 | 109 |
| **Random forest, balanced, `min_samples_leaf=20`** | **0.760** | **0.79** | **0.53** | **295** | **259** |
| XGBoost, `scale_pos_weight=2.8` | 0.742 | 0.78 | 0.51 | 293 | 282 |

\* From an earlier run. The saved notebook shows the balanced version; remove `class_weight="balanced"` to run this one.

What I took from this:

- **Class weights changed logistic regression a lot.** Recall went from 0.56 to 0.79, at the cost of more false alarms.
- **Class weights were not enough for the fully grown forest.** It overfit (0.998 train accuracy against 0.784 test) and caught only 48% of churners. Requiring at least 20 samples per leaf brought train and test accuracy close together (0.781 and 0.760) and raised recall to 0.79.
- **The three best models are close.** The tuned random forest caught about as many churners as the others with somewhat fewer false alarms, so I chose it. The gap is small and comes from a single split.

## Why the model predicts churn (SHAP)

![SHAP summary plot](images/shap_summary.png)

The most influential features were month-to-month contract, tenure, fiber optic internet, two-year contract and electronic check. This matches the patterns found in the exploration step.

Example for one customer:

![SHAP waterfall plot](images/shap_waterfall.png)

The model starts from a base value of 0.499 and ends at a churn score of 0.039 for this customer, mainly because of a two-year contract and long tenure.

SHAP explains how the model uses the features. It does not prove that a feature causes churn.

## Choosing a threshold

Results for the chosen random forest at different cut-offs:

| Threshold | Recall | Precision | Churners caught | Churners missed | False alarms |
|---|---|---|---|---|---|
| 0.3 | 0.92 | 0.44 | 344 | 30 | 444 |
| **0.4** | **0.84** | **0.49** | **315** | **59** | **332** |
| 0.5 | 0.79 | 0.53 | 295 | 79 | 259 |
| 0.6 | 0.68 | 0.58 | 253 | 121 | 181 |

I chose **0.4**. It catches 84% of churners with 332 false alarms. The reasoning is that missing a churner should cost more than sending an unnecessary retention offer. That is an assumption, because the dataset has no real cost figures.

## Limitations

- The model and the threshold were both chosen using the test set, so the scores may be slightly optimistic.
- Results come from one train/test split, without cross-validation.
- Because of class weighting, the scores are useful for ranking customers but should not be read as true churn probabilities.

## How to run

1. Clone the repository and install the packages:

   ```
   git clone https://github.com/Peeyushnaik/telco-churn-prediction.git
   cd telco-churn-prediction
   pip install -r requirements.txt
   ```

2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in this folder. It is not included in the repository.
3. Open `telco_churn.ipynb` in Jupyter, VS Code or Google Colab and run the cells from top to bottom. In Colab, upload the CSV to the session first.

## Next steps

- Choose the model and threshold with cross-validation or a separate validation set, keeping the test set for one final check
- Compare models with ROC-AUC and precision-recall curves
- Pick the threshold from estimated costs of a lost customer and a retention offer
- Calibrate the scores so they can be read as probabilities
