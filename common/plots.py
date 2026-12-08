import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
def plot_counts(df, columns, ncols=2, figsize_per_plot=(5, 4), color="steelblue"):
    nrows = -(-len(columns) // ncols)   
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, col in zip(axes, columns):
        sns.countplot(data=df, x=col, ax=ax, color=color)
        ax.bar_label(ax.containers[0], padding=2)
        ax.margins(y=0.1)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for ax in axes[len(columns):]:      
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()

def plot_boxplots(df, columns, ncols=3, figsize_per_plot=(4, 3.5), color="steelblue"):
    nrows = -(-len(columns) // ncols)   
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, col in zip(axes, columns):
        sns.boxplot(data=df, y=col, ax=ax, color=color)
        ax.set_title(f"Boxplot of {col}")
        ax.set_ylabel(col)

    for ax in axes[len(columns):]:     
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()


def plot_histograms(df, columns, ncols=3, bins=30, kde=False,
                    figsize_per_plot=(4.5, 3.5), color="steelblue"):
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, col in zip(axes, columns):
        sns.histplot(data=df, x=col, bins=bins, kde=kde, ax=ax, color=color)
        ax.set_title(f"Histogram of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for ax in axes[len(columns):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()


def plot_pairplot(df, columns, hue=None, corner=True, diag_kind="hist",
                  height=2, alpha=0.5):
    cols = list(columns) + ([hue] if hue and hue not in columns else [])
    g = sns.pairplot(
        df[cols],
        vars=columns,
        hue=hue,
        corner=corner,
        diag_kind=diag_kind,
        height=height,
        plot_kws={"alpha": alpha, "s": 15},
    )
    g.figure.suptitle("Pairplot", y=1.02)
    plt.show()
def plot_scatter(df, x_columns, y, hue=None, ncols=3, figsize_per_plot=(4.5, 3.5),
                 alpha=0.5, s=20, color="steelblue", regline=False, log_y=False):
    nrows = -(-len(x_columns) // ncols)   # làm tròn lên
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, col in zip(axes, x_columns):
        if hue:
            sns.scatterplot(data=df, x=col, y=y, hue=hue, ax=ax, alpha=alpha, s=s)
        elif regline:
            sns.regplot(data=df, x=col, y=y, ax=ax, color=color,
                        scatter_kws={"alpha": alpha, "s": s},
                        line_kws={"color": "red"})
        else:
            sns.scatterplot(data=df, x=col, y=y, ax=ax, alpha=alpha, s=s, color=color)

        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"{y} vs {col}")
        ax.set_xlabel(col)
        ax.set_ylabel(y)

    for ax in axes[len(x_columns):]:      # ẩn các ô thừa
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()
def plot_corr_heatmap(df, columns, method="spearman", figsize=(8, 6),
                      annot=True, mask_upper=True, cmap="coolwarm"):

    corr = df[columns].corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool)) if mask_upper else None

    plt.figure(figsize=figsize)
    sns.heatmap(
        corr, mask=mask, annot=annot, fmt=".2f",
        cmap=cmap, vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
    )
    plt.title(f"{method.capitalize()} correlation")
    plt.tight_layout()
    plt.show()

    return corr
def plot_resid_diagnostics(fitted, resid, bins=40, figsize=(15, 4), color="steelblue"):
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    sns.scatterplot(x=fitted, y=resid, ax=axes[0], alpha=0.5, s=15, color=color)
    axes[0].axhline(0, color="red", ls="--")
    axes[0].set(title="Residuals vs Fitted", xlabel="Fitted", ylabel="Residual")

    sns.histplot(resid, bins=bins, kde=True, ax=axes[1], color=color)
    axes[1].set(title="Residual histogram", xlabel="Residual")

    sm.qqplot(resid, line="s", ax=axes[2], markersize=3)
    axes[2].set_title("Normal Q-Q")

    plt.tight_layout()
    plt.show()


def plot_resid_vs_x(df, columns, resid, ncols=3, figsize_per_plot=(4.5, 3.5),
                    alpha=0.5, s=15, color="steelblue"):
    nrows = -(-len(columns) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, col in zip(axes, columns):
        sns.scatterplot(x=df[col], y=resid, ax=ax, alpha=alpha, s=s, color=color)
        ax.axhline(0, color="red", ls="--")
        ax.set(title=f"Residual vs {col}", xlabel=col, ylabel="Residual")

    for ax in axes[len(columns):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()