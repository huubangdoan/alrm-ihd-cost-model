"""Notebook-facing helpers for the ischemic heart disease cost analysis."""

from itertools import product
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .plots import (
    plot_boxplots,
    plot_corr_heatmap,
    plot_counts,
    plot_histograms,
    plot_pairplot,
    plot_resid_diagnostics,
    plot_resid_vs_x,
    plot_scatter,
)
from .stats import quantitative_summary

AIC_PENALTY_MULTIPLIER = 2
CP_PENALTY_MULTIPLIER = 2
NORMAL_LOG_LIKELIHOOD_CONSTANT = np.log(2 * np.pi) + 1
PRESS_DENOMINATOR_TOLERANCE = np.finfo(float).eps
BINARY_OPTIONS = (False, True)


def build_features(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    count_predictors: Sequence[str],
    interaction_term: str,
) -> pd.DataFrame:
    """Return predictor features with log1p, square, and one interaction.

    Args:
        frame: Input rows; it is not modified.
        predictors: Original predictor columns to include.
        count_predictors: Predictors for which to add log1p and square terms.
        interaction_term: A colon-separated pair of predictor names.

    Returns:
        A new DataFrame containing the requested and derived features.
    """
    features = frame[list(predictors)].astype(float).copy()
    for predictor in count_predictors:
        features[f"{predictor}_log1p"] = np.log1p(features[predictor])
        features[f"{predictor}_sq"] = features[predictor] ** 2
    left, right = interaction_term.split(":")
    features[interaction_term] = features[left] * features[right]
    return features


def candidate_terms_are_valid(
    terms: Sequence[str],
    predictors: Sequence[str],
    count_predictors: Sequence[str],
    interaction_term: str,
) -> bool:
    """Check candidate-term names, count forms, and interaction hierarchy.

    Args:
        terms: Terms included in one candidate model.
        predictors: Allowed original predictor names.
        count_predictors: Predictors with optional log1p or quadratic forms.
        interaction_term: Interaction name and its colon-separated operands.

    Returns:
        Whether the candidate contains only allowed, hierarchically valid terms.
    """
    selected = set(terms)
    transformed = {
        f"{predictor}_{suffix}"
        for predictor in count_predictors
        for suffix in ("log1p", "sq")
    }
    if not selected.issubset(set(predictors) | transformed | {interaction_term}):
        return False

    for predictor in count_predictors:
        log_term = f"{predictor}_log1p"
        square_term = f"{predictor}_sq"
        if log_term in selected and (
            predictor in selected or square_term in selected
        ):
            return False
        if square_term in selected and predictor not in selected:
            return False

    if interaction_term in selected:
        left, right = interaction_term.split(":")
        if not {left, right}.issubset(selected):
            return False
        if any(
            term in selected
            for term in (
                f"{left}_log1p",
                f"{left}_sq",
                f"{right}_log1p",
                f"{right}_sq",
            )
        ):
            return False
    return True


def candidate_model_terms(
    base_predictors: Sequence[str],
    count_predictors: Sequence[str],
    form_options: Sequence[Optional[str]],
    interaction_term: str,
) -> Iterator[Tuple[str, ...]]:
    """Yield unique candidate subsets respecting count and interaction rules.

    Args:
        base_predictors: Predictors considered as individual optional terms.
        count_predictors: Predictors with optional linear/log1p/quadratic forms.
        form_options: Per-count choices: None, linear, log1p, or quadratic.
        interaction_term: Optional interaction with colon-separated operands.

    Yields:
        Sorted tuples of valid candidate terms without duplicates.
    """
    predictors = list(base_predictors) + list(count_predictors)
    seen = set()
    for base_flags in product(BINARY_OPTIONS, repeat=len(base_predictors)):
        base_terms = [
            term for term, include in zip(base_predictors, base_flags) if include
        ]
        for forms in product(form_options, repeat=len(count_predictors)):
            selected = base_terms[:]
            for predictor, form in zip(count_predictors, forms):
                if form == "linear":
                    selected.append(predictor)
                elif form == "log1p":
                    selected.append(f"{predictor}_log1p")
                elif form == "quadratic":
                    selected.extend([predictor, f"{predictor}_sq"])
            for include_interaction in BINARY_OPTIONS:
                terms = selected + ([interaction_term] if include_interaction else [])
                if not candidate_terms_are_valid(
                    terms, predictors, count_predictors, interaction_term
                ):
                    continue
                candidate = tuple(sorted(terms))
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate


def fit_ols_model(
    response: Sequence[float],
    features: pd.DataFrame,
    terms: Sequence[str],
) -> Any:
    """Fit OLS using selected feature columns and an intercept.

    Args:
        response: Response values aligned with the feature rows.
        features: DataFrame containing candidate predictor columns.
        terms: Feature columns included in the model.

    Returns:
        The fitted statsmodels OLS results object.
    """
    design = features[list(terms)]
    design = sm.add_constant(design, has_constant="add")
    return sm.OLS(response, design).fit()


def compute_press(model: Any) -> float:
    """Return the leave-one-out PRESS statistic for a fitted OLS model.

    Args:
        model: Fitted statsmodels OLS results.

    Returns:
        Sum of squared deleted residuals.
    """
    influence = model.get_influence()
    deleted_residuals = model.resid / (1 - influence.hat_matrix_diag)
    return float(np.square(deleted_residuals).sum())


def compare_count_forms(
    linear_terms: Sequence[str],
    count_predictors: Sequence[str],
    forms: Sequence[str],
    features: pd.DataFrame,
    response: Sequence[float],
) -> pd.DataFrame:
    """Compare linear, log1p, and quadratic forms for count predictors."""
    rows = []
    for predictor in count_predictors:
        for form in forms:
            terms = [term for term in linear_terms if term != predictor]
            if form == "linear":
                terms.append(predictor)
            elif form == "log1p":
                terms.append(f"{predictor}_log1p")
            elif form == "quadratic":
                terms.extend([predictor, f"{predictor}_sq"])
            else:
                raise ValueError(f"Unsupported count-predictor form: {form}")
            model = fit_ols_model(response, features, terms)
            rows.append({
                "Predictor": predictor,
                "Form": form,
                "AIC": model.aic,
                "SBC": model.bic,
                "PRESS": compute_press(model),
                "Added-square p": model.pvalues.get(
                    f"{predictor}_sq", np.nan
                ),
            })
    return pd.DataFrame(rows)


def score_ols_candidate(
    terms: Sequence[str],
    features: pd.DataFrame,
    response: Sequence[float],
    sigma_squared_full: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Score one OLS subset by PRESS and, optionally, Cp/AIC/SBC.

    Args:
        terms: Feature names in the candidate subset.
        features: DataFrame containing the candidate feature columns.
        response: Response values aligned with feature rows.
        sigma_squared_full: Full-model residual variance for Mallows Cp.

    Returns:
        Candidate metadata and scores, or None for a singular or invalid fit.
    """
    matrix = np.column_stack([
        np.ones(len(response)),
        *[features[term].to_numpy(dtype=float) for term in terms],
    ])
    q_matrix, r_matrix = np.linalg.qr(matrix, mode="reduced")
    parameter_count = matrix.shape[1]
    if np.linalg.matrix_rank(r_matrix) < parameter_count:
        return None

    response_values = np.asarray(response, dtype=float)
    coefficients = np.linalg.solve(r_matrix, q_matrix.T @ response_values)
    residuals = response_values - matrix @ coefficients
    sse = float(residuals @ residuals)
    if not np.isfinite(sse) or sse <= 0:
        return None

    leverage = np.square(q_matrix).sum(axis=1)
    denominator = 1 - leverage
    if np.any(denominator <= PRESS_DENOMINATOR_TOLERANCE):
        return None
    press = float(np.square(residuals / denominator).sum())
    if not np.isfinite(press):
        return None

    result = {
        "terms": tuple(terms),
        "term_count": len(terms),
        "parameter_count": parameter_count,
        "PRESS": press,
        "terms_text": ", ".join(terms) if terms else "(intercept only)",
    }
    if sigma_squared_full is not None:
        likelihood_term = len(response_values) * (
            NORMAL_LOG_LIKELIHOOD_CONSTANT + np.log(sse / len(response_values))
        )
        result.update({
            "Cp": (
                sse / sigma_squared_full
                - len(response_values)
                + CP_PENALTY_MULTIPLIER * parameter_count
            ),
            "AIC": likelihood_term + AIC_PENALTY_MULTIPLIER * parameter_count,
            "SBC": likelihood_term + np.log(len(response_values)) * parameter_count,
        })
    return result


def format_p_value(
    value: float,
    cutoff: float,
    digits: int,
) -> str:
    """Format a p-value using a threshold and fixed decimal precision.

    Args:
        value: P-value to format; missing values produce an empty string.
        cutoff: Values below this threshold use a less-than label.
        digits: Number of decimals shown for values at or above the cutoff.

    Returns:
        A compact p-value string.
    """
    if pd.isna(value):
        return ""
    if value < cutoff:
        return f"<{cutoff:.{digits}f}"
    return f"{value:.{digits}f}"
