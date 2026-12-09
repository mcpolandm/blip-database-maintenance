
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


ANALYSIS_DIR = Path("data/analysis-chain")
INPUT_FILE = ANALYSIS_DIR / "per_transition_results.csv"
OUTPUT_DIR = ANALYSIS_DIR / "figures"

POLICIES = ["recompute", "text_diff", "distance", "provenance", "provenance_aware"]

POLICY_COLORS = {
    "recompute": "black",
    "text_diff": "tab:blue",
    "distance": "tab:orange",
    "provenance": "tab:green",
    "provenance_aware": "tab:red",
}


def load_data():
    df = pd.read_csv(INPUT_FILE)

    required = {"chain_id", "task_id", "task_type", "step_idx", "policy", "correct", "recomputed",
                "one_time_setup_total_tokens", "per_edit_total_tokens"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    for col in ("correct", "recomputed"):
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.lower().map(
                {"true": True, "false": False, "1": True, "0": False}
            )
        if df[col].isna().any():
            raise ValueError(f"Could not parse all values in {col}")
        df[col] = df[col].astype(bool)

    df["step_idx"] = pd.to_numeric(df["step_idx"])
    df["one_time_setup_total_tokens"] = pd.to_numeric(df["one_time_setup_total_tokens"]).fillna(0)
    df["per_edit_total_tokens"] = pd.to_numeric(df["per_edit_total_tokens"]).fillna(0)
    df["stale_skip"] = (~df["correct"]) & (~df["recomputed"])
    df["skipped"] = ~df["recomputed"]
    return df


def aggregate_by_policy(df):
    rows = []
    for policy, group in df.groupby("policy"):
        skipped = group[group["skipped"]]
        rows.append({
            "policy": policy,
            "accuracy": group["correct"].mean(),
            "recompute_rate": group["recomputed"].mean(),
            "recompute_savings": 1 - group["recomputed"].mean(),
            "stale_answer_rate": group["stale_skip"].sum() / len(skipped) if len(skipped) else 0,
        })
    return pd.DataFrame(rows)


def aggregate_by_revision(df):
    return df.groupby(["policy", "step_idx"]).agg(
        accuracy=("correct", "mean"),
        recompute_rate=("recomputed", "mean"),
        incremental_tokens=("per_edit_total_tokens", "mean"),
    ).reset_index().sort_values(["policy", "step_idx"])


def aggregate_lifecycle_cost(df):
    per_chain = df.groupby(["chain_id", "task_id", "policy"]).agg(
        setup_tokens=("one_time_setup_total_tokens", "first"),
        edit_tokens=("per_edit_total_tokens", "sum"),
        accuracy=("correct", "mean"),
    ).reset_index()
    per_chain["lifecycle_tokens"] = per_chain["setup_tokens"] + per_chain["edit_tokens"]
    return per_chain


def aggregate_cumulative_cost(df):
    result = df.sort_values(["chain_id", "task_id", "policy", "step_idx"]).copy()
    groups = ["chain_id", "task_id", "policy"]
    result["setup_tokens"] = result.groupby(groups)["one_time_setup_total_tokens"].transform("first")
    result["cumulative_tokens"] = (
        result["setup_tokens"] + result.groupby(groups)["per_edit_total_tokens"].cumsum()
    )
    return result.groupby(["policy", "step_idx"]).agg(
        accuracy=("correct", "mean"),
        cumulative_tokens=("cumulative_tokens", "mean"),
    ).reset_index().sort_values(["policy", "step_idx"])


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_scatter(df, x, y, xlabel, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(8, 6))
    label_offsets = {"recompute": (8, 10), "text_diff": (8, -12)}
    markers = {"recompute": "s", "text_diff": "o"}
    for _, row in df.iterrows():
        policy = row["policy"]
        ax.scatter(row[x], row[y], marker=markers.get(policy, "o"), label=policy, color=POLICY_COLORS[policy])
        ax.annotate(policy, (row[x], row[y]), xytext=label_offsets.get(policy, (5, 5)), textcoords="offset points")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.3)
    save_plot(filename)


def plot_accuracy_vs_recompute(summary):
    plot_scatter(summary, "recompute_rate", "accuracy", "Recompute rate", "Accuracy",
                 "Accuracy vs. Recompute Rate", "accuracy_vs_recompute.png")


def plot_accuracy_over_revisions(revision_summary):
    fig, ax = plt.subplots(figsize=(9, 6))
    for policy in POLICIES:
        group = revision_summary[revision_summary["policy"] == policy]
        if not group.empty:
            ax.plot(group["step_idx"], group["accuracy"], marker="o", label=policy, color=POLICY_COLORS[policy])
    ax.set(xlabel="Revision step", ylabel="Accuracy", title="Accuracy Over Revisions", ylim=(0, 1.05))
    ax.set_xticks(sorted(revision_summary["step_idx"].unique()))
    ax.set_ylim(0.85, 1.01)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_plot("accuracy_over_revisions.png")


def plot_accuracy_vs_lifecycle_cost(per_chain):
    summary = per_chain.groupby("policy").agg(
        accuracy=("accuracy", "mean"),
        lifecycle_tokens=("lifecycle_tokens", "mean"),
    ).reset_index()
    plot_scatter(summary, "lifecycle_tokens", "accuracy", "Mean lifecycle tokens per chain/task",
                 "Accuracy", "Accuracy vs. Lifecycle Cost", "accuracy_vs_lifecycle_cost.png")


def plot_cost_over_revisions(revisions):
    fig, ax = plt.subplots(figsize=(10, 6))
    for policy, group in revisions.groupby("policy"):
        group = group.sort_values("step_idx")
        ax.plot(group["step_idx"], group["incremental_tokens"].cumsum(), marker="o", label=policy, color=POLICY_COLORS[policy])
    ax.set_xlabel("Revision step")
    ax.set_ylabel("Cumulative lifecycle tokens")
    ax.set_title("Cumulative Cost over Revisions")
    ax.legend()
    ax.set_xticks(sorted(revisions["step_idx"].unique()))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cost_over_revisions.png", dpi=300)
    plt.close(fig)


def plot_recompute_savings_vs_staleness(summary):
    plot_scatter(summary, "recompute_savings", "stale_answer_rate", "Recompute savings",
                 "Stale-answer rate among skipped answers", "Recompute Savings vs. Stale-Answer Rate",
                 "recompute_savings_vs_staleness.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    summary = aggregate_by_policy(df)
    revisions = aggregate_by_revision(df)
    lifecycle = aggregate_lifecycle_cost(df)
    cumulative = aggregate_cumulative_cost(df)

    plot_accuracy_vs_recompute(summary)
    plot_accuracy_over_revisions(revisions)
    plot_accuracy_vs_lifecycle_cost(lifecycle)
    plot_cost_over_revisions(revisions)
    plot_recompute_savings_vs_staleness(summary)

    print(f"Saved five figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
