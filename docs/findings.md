# ALRM ischemic heart disease cost model — findings

## Scope and analysis decisions

The source file contains 788 subscribers. Three have `Cost = 0` (IDs 96, 370,
and 402); the other 785 have positive cost. The EDA retains all 788 rows.
Box–Cox and log-cost analyses use only the 785 positive-cost rows; no constant
was added to zero costs. The notebooks assert these sample counts and read the
raw CSV independently:

- [01_eda.ipynb](../src/notebooks/01_eda.ipynb)
- [02_diagnosis.ipynb](../src/notebooks/02_diagnosis.ipynb)
- [03_model_selection.ipynb](../src/notebooks/03_model_selection.ipynb)
- [04_model_validation.ipynb](../src/notebooks/04_model_validation.ipynb)

Unless stated otherwise, tests use a two-sided 5% significance level. The
primary coefficient table is ordinary least squares (OLS) on `ln(Cost)`.
Predictors are treated as recorded numeric values, with Gender represented as
a binary indicator. The coefficient p-values are conventional OLS results;
they are not heteroscedasticity-robust.

## Results

### 1. Does Box–Cox support `ln(Cost)`?

Yes. The estimated Box–Cox lambda is **−0.0176**, with a 95% profile-likelihood
interval of **[−0.0501, 0.0150]**. Since the interval contains 0, the
logarithmic transformation is supported. Zero costs are excluded from this
calculation because Box–Cox is applied to positive costs here.

### 2. Which factors are significantly associated with cost?

In the full log-cost linear model (785 cases, 9 parameters), the following
positive associations are significant at 5%:

| Predictor | Estimate on log-cost scale | p-value |
|---|---:|---:|
| Interventions | 0.2001 | <0.001 |
| ER visits | 0.0545 | 0.007 |
| Complications | 0.7424 | <0.001 |
| Comorbidities | 0.0534 | <0.001 |
| Duration (days) | 0.0026 | <0.001 |

Age (−0.0115, p=0.077), Gender (−0.0727, p=0.484), and tracked drugs
(−0.0610, p=0.203) are not significant at this threshold. These are adjusted
associations under the specified linear model, not causal effects. For a
log-response model, a coefficient is on the log-cost scale; interpreting it as
a percentage change assumes the corresponding linear term is appropriate.

### 3. Should count predictors use logs or quadratic terms?

The table compares one count form at a time in the otherwise-linear full model.
Lower AIC, SBC, and PRESS are preferred; the added-square p-value tests the
quadratic term in that comparison.

| Predictor | Form | AIC | SBC | PRESS | Added-square p |
|---|---|---:|---:|---:|---:|
| Interventions | Linear | 2527.398 | 2569.389 | 1163.394 | — |
|  | log1p | 2410.525 | 2452.516 | 994.322 | — |
|  | Quadratic | **2397.315** | **2443.972** | **984.402** | <0.001 |
| Drugs | Linear | 2527.398 | 2569.389 | **1163.394** | — |
|  | log1p | 2529.029 | 2571.021 | 1163.926 | — |
|  | Quadratic | **2520.780** | **2567.437** | 1169.316 | 0.004 |
| Duration | Linear | 2527.398 | 2569.389 | 1163.394 | — |
|  | log1p | **2470.582** | **2512.574** | **1081.580** | — |
|  | Quadratic | 2515.509 | 2562.166 | 1145.999 | <0.001 |

Interventions are best represented quadratically among these alternatives;
duration is best represented as `log1p(Duration)`. For drugs, `log1p` does not
help. The quadratic drug term improves AIC/SBC and is statistically
significant, but has worse PRESS than the linear form; the best-subsets AIC,
SBC, and PRESS models also omit drugs. Therefore the evidence for adding a
quadratic drug term is mixed, and it is not selected for the final
predictive subsets.

### 4. Does the intervention effect differ by gender?

No evidence of an interaction was found in the full linear log-cost model:
the Gender × Interventions estimate is **−0.0163**, nested-model **F=0.7661**
(1 df), **p=0.3817**. The interaction is not significant at 5%.

### 5. Which cases are outlying or influential, and do they change conclusions?

The five cases with absolute studentized residual greater than 3 are IDs
**5, 45, 71, 316, and 319**. The sensitivity refit also treats a case as
strongly influential if Cook's distance exceeds 0.1; the union is the same
five IDs. Broader diagnostic screens flag 206 cases at least once (screens
overlap): 80 high-leverage, 44 high-Cook's-distance, 44 high-DFFITS, and 173
high-DFBETAS; 44 meet at least three screening criteria.

Removing only the five strong cases for sensitivity analysis (n=780) changes
R² from **0.5900** to **0.6157**, but changes **no coefficient signs or
5%-level significance conclusions**. This supports the stated conclusions
against those cases. AIC values for the full and reduced fits should not be
compared directly because they use different sample sizes. The broader
screening flags are diagnostic prompts, not a basis for automatically
discarding 206 subscribers.

### 6. Which subsets do Cp, AIC, SBC, and PRESS select?

There are **2,304** valid hierarchical candidate subsets. Cp is selected by
choosing the model whose Cp is closest to its parameter count; AIC, SBC, and
PRESS are minimized.

| Criterion | Selected predictors/terms | Parameters | Criterion value |
|---|---|---:|---:|
| Cp | Age, Comorbidities, Complications, Drugs, Duration, ER visits, Gender, Interventions | 9 | Cp = 9.000 |
| AIC | Age, Comorbidities, Complications, `Duration_log1p`, ER visits, Interventions, `Interventions_sq` | 8 | AIC = 2354.116 |
| SBC | Comorbidities, Complications, `Duration_log1p`, ER visits, Interventions, `Interventions_sq` | 7 | SBC = 2389.095 |
| PRESS | Age, Comorbidities, Complications, `Duration_log1p`, ER visits, Interventions, `Interventions_sq` | 8 | PRESS = 926.561 |

AIC and PRESS select the same terms; SBC selects the same model without Age.
Cp selects the complete linear main-effects model.

### 7. How does validation MSPR compare with MSE?

With a reproducible 50/50 split (seed 42) stratified by Gender, there are 392
training and 393 validation cases. The PRESS-selected OLS model is selected
using training data only. On log cost, its training MSE is **1.136076** and
validation MSPR is **1.196950**, a ratio of **1.054** (validation MSPR is
about 5.4% higher).

### 8. Does the neural network predict better?

No, not on this validation half. The one-hidden-layer, 8-unit MLP has training
MSE **1.100802** but validation MSPR **1.235317**. Its validation MSPR is about
**3.2% higher** than the OLS model's 1.196950. Thus its lower training error
does not translate to better holdout prediction in this split. The MLP used
train-only feature scaling and target standardization, with early stopping;
this is one random split, not repeated cross-validation.

### 9. What is the new-subscriber prediction interval in dollars?

Using numeric medians and the Gender mode from the training half, the
representative profile is Age 59, Gender 0, 3 ER visits, 0 complications,
1 comorbidity, 3 interventions, 0 tracked drugs, and 166 treatment days. The
back-transformed predicted median cost is **$402.89** and the **95% OLS
prediction interval is $48.38 to $3,355.00**.

The interval is computed on log cost with the ordinary normal-theory OLS
observation interval and then exponentiated. It is an interval for a new
subscriber under the selected model, not a confidence interval for the mean.
The exponentiated fitted log value is a conditional median, not a
retransformed arithmetic-mean estimate.

## Assumptions and limitations

- The Breusch–Pagan test rejects constant variance for the full log-cost OLS
  model (LM=96.6374, F=13.6176; both p<0.001). Conventional OLS standard
  errors and the normal-theory prediction interval therefore require caution;
  the interval's stated assumptions are not fully supported by this test.
- Count-form comparisons are exploratory, and the many candidate models and
  coefficient tests increase selection uncertainty. The subset criteria do
  not establish causal relationships.
- Validation uses one gender-stratified random split. Its MSPR estimates
  performance for that split; it does not quantify split-to-split variability
  or replace external validation.
- The dataset represents subscribers with claims from 1998–1999. Findings may
  not generalize to other populations, care settings, or cost periods.

Run this command from the repository root with a Python environment containing
the notebook dependencies. The Python process starts at the repository root
and sets each notebook kernel's working directory to `src/notebooks`, which is
required by the notebooks' relative data-path resolution:

```powershell
python -c "import nbformat; from nbclient import NotebookClient; from pathlib import Path; root=Path.cwd(); names=['01_eda.ipynb','02_diagnosis.ipynb','03_model_selection.ipynb','04_model_validation.ipynb']; [NotebookClient(nbformat.read(root/'src'/'notebooks'/name, as_version=4), timeout=600, kernel_name='python3').execute(cwd=str(root/'src'/'notebooks')) for name in names]"
```

Each notebook reads the raw CSV and includes sample checks.