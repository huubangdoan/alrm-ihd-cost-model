def quantitative_summary(df, columns, round_to=2):
    data = df[columns]
    summary = data.quantile([0, 0.25, 0.5, 0.75, 1]).T
    summary.columns = ["Min", "Q1", "Median", "Q3", "Max"]
    summary["Mean"] = data.mean()
    summary["Std"] = data.std()
    summary["Missing"] = data.isna().sum()
    summary = summary[["Min", "Q1", "Median", "Q3", "Max", "Mean", "Std", "Missing"]]
    summary = summary.round(round_to)
    summary["Missing"] = summary["Missing"].astype(int)
    return summary