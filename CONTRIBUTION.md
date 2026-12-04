# Contribution Guidelines

Rules for working on the **ALRM – Ischemic Heart Disease Cost Model** repository. Please read this before you open a pull request.

## 1. Team Members

| Name | GitHub | Role |
|---|---|---|
| Đoàn Hữu Bằng | [huubangdoan](https://github.com/huubangdoan) | |
| Lê Phương Châu | _github-username_ | |

## 2. Repository Structure

```
alrm-ihd-cost-model/
├── common/              # Shared, reusable functions (plots.py, stats.py, ...)
├── config/              # Configuration files
├── data/
│   └── raw/             # Original data, never edit by hand
├── docs/                # Findings, reports, column descriptions
├── src/
│   └── notebooks/       # Numbered notebooks (01_eda.ipynb, 02_..., ...)
├── test/
└── README.md
```

## 3. Clean Code Rules

1. **Naming**
   - Variables, functions, and files: `snake_case` (`plot_counts`, `quantitative_summary`).
   - Constants: `UPPER_SNAKE_CASE` (`DATA_PATH`, `NCOLS`, `RANDOM_STATE`).
   - Function names start with a verb: `plot_`, `compute_`, `load_`, `build_`.
   - Names must say what the thing is. No `a`, `tmp`, `df2`, `x1`.
2. **One function, one job.** If a function does two things, split it.
3. **No magic numbers.** Every numeric value is stored in a named variable (see Section 5).
4. **No hard-coded column names inside functions.** Pass column names as parameters.
5. **Do not modify the input DataFrame inside a function.** Work on a copy (`df.copy()`) and return the result.
6. **Every function in `common/` has a docstring** that states what it does, what each parameter means, and what it returns.
7. **No unused imports, variables, or commented-out code.** Delete them; Git keeps the history.
8. **No absolute paths.** Use `pathlib.Path` and paths relative to the repo root.
9. **Set random seeds through a constant** (`RANDOM_STATE = 42`), never inline.
10. **Keep lines under 100 characters** and use 4 spaces for indentation.

## 4. Adding and Using Functions in `common/`

### 4.1 Adding a function

- Put a function in the module that matches its purpose:
  - plotting → `common/plots.py`
  - statistics and summary tables → `common/stats.py`
  - If neither fits, create a new module with a clear name (for example `common/preprocessing.py`).
- If you create a new function, check that nothing similar already exists in `common/`.
- A function in `common/` must be **generic**: it works for any DataFrame and any list of columns, not only for this dataset.
- A function in `common/` must have **no side effects** other than drawing a plot. It does not read files, change global variables, or print long output.
- Save the file before you use it in a notebook.

### 4.2 Importing into a notebook

Put this in the first code cell of every notebook. The notebooks live in `src/notebooks/`, so the repo root is two levels up.

```python
import sys
from pathlib import Path

ROOT = Path.cwd().resolve().parents[1]   # src/notebooks -> src -> repo root
sys.path.append(str(ROOT))

from common.plots import plot_counts, plot_boxplots
from common.stats import quantitative_summary
```

While you are editing files in `common/`, add these two lines at the top of the same cell so the notebook reloads your changes automatically:

```python
%load_ext autoreload
%autoreload 2
```

If you see `ImportError: cannot import name ...`, save the file, then **Restart** the kernel and run the notebook again.

## 5. Numeric Parameters Must Be Passed Through Variables

Every function call that takes a numeric parameter must receive it through a **named variable**, not as a literal number. Define the variables in one "constants" cell near the top of the notebook.

```python
# Constants
NCOLS = 3
ALPHA = 0.5
BINS = 40
RANDOM_STATE = 42
TEST_SIZE = 0.5

# Good
plot_boxplots(df, quantitative, ncols=NCOLS)
plot_scatter(df, predictors, y="Cost", alpha=ALPHA)

# Bad
plot_boxplots(df, quantitative, ncols=3)
plot_scatter(df, predictors, y="Cost", alpha=0.5)
```

Why: one place to change a value, and every figure in the notebook stays consistent.

## 6. Notebook Rules

### 6.1 Naming and numbering

- Every notebook name starts with a **two-digit number**, then a short topic in `snake_case`:

  ```
  01_eda.ipynb
  02_diagnostics.ipynb
  03_modeling.ipynb
  ```

- The number is the order in which the notebooks must be run. Do not skip or reuse numbers.
- A notebook should depend only on the raw data and on `common/`, not on another notebook's variables. If it needs a processed file, save it in `data/processed/` and name it after the notebook that created it (for example `01_eda_clean.csv`).

### 6.2 Structure

Each notebook follows this order:

1. **Title and goal** (markdown): what question this notebook answers.
2. **Imports and setup**: libraries, `sys.path`, imports from `common/`.
3. **Constants**: every number used later (see Section 5).
4. **Load data**: read from `data/raw/` with a relative path.
5. **Analysis sections**, each with a markdown heading and a short sentence of purpose.
6. **Summary** (markdown): the key findings in a few lines.

### 6.3 Before you commit

```markdown
- Before you commit, restart the kernel and run all cells.
- Remove long printed logs.
- Put findings in the docs folder.
```

In detail:

- **Restart the kernel and run all cells from top to bottom.** The notebook must run with no errors and no dependence on cells that were run out of order.
- **Remove long printed output.** Do not print a whole DataFrame; use `df.head()` or a summary function. Keep plots and short tables only.
- **Put findings in `docs/`.** Write conclusions in a markdown file named after the notebook, for example `docs/01_eda_findings.md`. The notebook may keep a one-paragraph summary, but the full discussion lives in `docs/`.
- Delete empty cells and cells you no longer use.
