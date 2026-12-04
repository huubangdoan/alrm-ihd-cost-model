# Workflow

How we move from raw data to the best regression model for the **ALRM – Ischemic Heart Disease Cost Model** project.

The work has two parts:

1. **EDA** runs once at the start.
2. **The modeling loop** (preprocessing → modeling → diagnostics) repeats until we find the best model.

```mermaid
flowchart TD
    A[Raw data] --> B[1. EDA]
    B --> C[2. Preprocessing]
    C --> D[3. Modeling]
    D --> E[4. Diagnostics]
    E --> F{Best model found?}
    F -- No --> C
    F -- Yes --> G[5. Final validation and prediction]
```

---

## 1. EDA (run once)

**Goal:** understand the data before changing it.

| Step | What to do |
|---|---|
| Load and inspect | Check shape, data types, missing values, duplicates, unique values per column |
| Split variable types | Separate quantitative and qualitative variables |
| Summaries | Five-number summary, mean, std, and missing values for quantitative variables; counts for qualitative variables |
| Distributions | Histograms, boxplots, bar charts |
| Relationships | Scatter plots against the response, pairplot, correlation heatmap |
| Issues list | Write down every problem found (skewness, zeros, rare categories, possible outliers) |

**Output:** the cleaned list of issues, saved in `docs/` (for example `docs/01_eda_findings.md`). This list drives the first round of preprocessing.

EDA is only for understanding. Do not remove rows or change variables here.

---

## 2. The Modeling Loop

Each pass through the loop is one **iteration**. In every iteration we change something, fit a model, check it, and decide whether to continue.

### 2.1 Preprocessing

**Goal:** prepare the data for the model, based on what EDA or the previous diagnostics showed.

Typical actions:

- Transform the response (Box-Cox, ln(total cost)).
- Transform predictors (log or quadratic terms for skewed count variables).
- Handle zeros before taking logs.
- Encode qualitative variables as indicator (dummy) variables.
- Add interaction terms (for example gender × interventions).
- Remove or keep outlying cases, with a written reason.

**Rule:** change **one thing at a time** where possible, so we know which change helped.

### 2.2 Modeling

**Goal:** fit candidate models on the preprocessed data.

- Fit the full model with all predictors.
- Test coefficients (t-tests) and compare nested models (F-test).
- Run best-subsets selection and compare criteria: Cp, AIC, SBC, PRESS, adjusted R².
- Keep a short list of the top candidate models, not only one.

### 2.3 Diagnostics

**Goal:** check whether the model is trustworthy.

| Check | Tool | What we look for |
|---|---|---|
| Linearity | Residuals vs fitted, partial regression plots | No pattern or curve |
| Constant variance | Residuals vs fitted, Breusch-Pagan test | Even spread, no funnel shape |
| Normality of errors | Q-Q plot, histogram of residuals, Shapiro-Wilk test | Points close to the line |
| Multicollinearity | VIF, correlation matrix | VIF well below 10 |
| Outlying Y cases | Studentized deleted residuals | Few cases beyond the cutoff |
| Outlying X cases | Leverage (hat values) | Cases far above the cutoff |
| Influential cases | Cook's distance, DFFITS, DFBETAS | Cases that change the fit when removed |

**Output of each diagnostics step:** a list of the problems found and the fix to try in the next iteration.

---

## 3. Iteration Log

Keep a table in `docs/` and add one row for every iteration. This shows the team how the model improved and why we made each choice.

| Iteration | Change made in preprocessing | Model fitted | Key metrics (Adj. R², AIC, SBC, PRESS) | Problems found in diagnostics | Next action |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |

---

## 4. When to Stop the Loop

We stop when **all** of these are true:

- Diagnostics show no serious violation of the regression assumptions.
- Influential cases have been examined, and the conclusions do not change in a way we cannot explain.
- Multicollinearity is not a problem.
- The best-subsets criteria (Cp, AIC, SBC, PRESS) point to the same or a very similar set of predictors.
- Further changes give only small improvement in the metrics.

If a problem cannot be fixed, we write it down as a limitation instead of looping forever.

---

## 5. After the Loop: Final Validation and Prediction

Once the best model is chosen:

1. Split the data at random into two halves (training and validation).
2. Refit the chosen model on the training half and compare **MSE** with **MSPR** on the validation half. A large gap means the model does not generalize well.
3. Train a neural network (Kutner, Chapter 13) on the same training half and compare its validation error with the linear model.
4. Compute the **prediction interval** for a new subscriber's cost and transform it back to dollars.
5. Write the final conclusions and limitations in `docs/`.

---

## 6. Suggested Notebook Order

Notebooks are numbered in the order they run (see `contribution.md`).

| Notebook | Stage |
|---|---|
| `01_eda.ipynb` | EDA |
| `02_preprocessing.ipynb` | Loop: preprocessing |
| `03_modeling.ipynb` | Loop: modeling |
| `04_diagnostics.ipynb` | Loop: diagnostics |
| `05_validation.ipynb` | Final validation, neural network, prediction interval |

Reusable code for each stage goes in `common/` and is imported into the notebooks.
