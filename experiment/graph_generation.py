import json
from os import path
from pathlib import Path
from adjustText import adjust_text
import matplotlib.pyplot as plt
import numpy as np

file_path = Path("data/analysis-8b/summary.json")

with file_path.open("r", encoding="utf-8") as f:
    file_results = json.load(f)

policies= ["distance", "provenance", "provenance_aware", "recompute", "text_diff"]
policy_colors = {
    "distance": "tab:blue",
    "provenance": "tab:orange",
    "provenance_aware": "tab:green",
    "always_recompute": "tab:red",
    "text_diff": "tab:purple"
}

def add_adjusted_labels(ax, points):
    texts = []

    for x, y, label in points:
        texts.append(ax.annotate(
            label,
            xy=(x, y),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=9,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
            zorder=5
        ))

    adjust_text(
        texts,
        ax=ax,
        expand=(1.5, 1.8),
        force_text=(1.0, 1.5),
        force_static=(0.5, 0.5),
        force_pull=(0.05, 0.1),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.8, alpha=0.8)
    )

def get_policy_data(task_type):
    return {data["policy"]: data for data in file_results if data["task_type"] == task_type}

def get_values(task_type, metric):
    data = get_policy_data(task_type)
    return [data.get(policy, {}).get(metric, 0) for policy in policies]

def plot_false_skip_vs_recompute(task_type):
    data = get_policy_data(task_type)
    fig, ax = plt.subplots(figsize=(8, 6))

    for policy in policies:
        d = data.get(policy)
        if d:
            ax.scatter(
                d["recompute_rate"],
                d["false_skip_rate"],
                s=120,
                color=policy_colors.get(policy, "gray"),
                label=policy,
                edgecolors="black",
                linewidths=0.5
            )

    ax.set_title(f"Invalidation Tradeoff ({task_type})")
    ax.set_xlabel("Recompute Rate")
    ax.set_ylabel("False-Skip Rate")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    ax.legend(
        title="Policy",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0
    )

    plt.tight_layout()
    plt.show()

def plot_accuracy_vs_recompute(task_type):
    data = get_policy_data(task_type)
    fig, ax = plt.subplots(figsize=(8, 6))

    for policy in policies:
        d = data.get(policy)
        if d:
            ax.scatter(
                d["recompute_rate"],
                d["accuracy"],
                s=120,
                color=policy_colors.get(policy, "gray"),
                label=policy,
                edgecolors="black",
                linewidths=0.5
            )

    ax.set_title(f"Accuracy vs. Recompute Rate ({task_type})")
    ax.set_xlabel("Recompute Rate")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    ax.legend(
        title="Policy",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0
    )

    plt.tight_layout()
    plt.show()

def plot_invalidation_errors(task_type):
    data = get_policy_data(task_type)
    false_skips = [data.get(p, {}).get("false_skip_rate", 0) for p in policies]
    false_recomputes = [data.get(p, {}).get("false_recompute_rate", 0) for p in policies]

    x = np.arange(len(policies))
    width = 0.35

    fig, ax = plt.subplots()
    ax.bar(x - width / 2, false_skips, width, label="False Skip")
    ax.bar(x + width / 2, false_recomputes, width, label="False Recompute")

    ax.set_title(f"Invalidation Errors ({task_type})")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_per_edit_tokens(task_type):
    data = get_policy_data(task_type)
    values = [data.get(p, {}).get("mean_incremental_tokens", 0) for p in policies]

    fig, ax = plt.subplots()
    ax.bar(policies, values)

    ax.set_title(f"Mean Per-Edit Token Cost ({task_type})")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Mean Tokens per Edit")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()

def plot_extraction_f1():
    data = get_policy_data("extraction")
    values = [data.get(p, {}).get("mean_extraction_token_f1", 0) for p in policies]

    fig, ax = plt.subplots()
    ax.bar(policies, values)

    ax.set_title("Extraction Quality (Token F1)")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Mean Token F1")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()

def plot_execution_time(task_type):
    data = get_policy_data(task_type)

    decision = [data.get(p, {}).get("mean_policy_decision_time_seconds", 0) for p in policies]
    provenance = [data.get(p, {}).get("mean_provenance_time_seconds", 0) for p in policies]

    x = np.arange(len(policies))
    width = 0.35

    fig, ax = plt.subplots()
    ax.bar(x - width / 2, decision, width, label="Policy Decision")
    ax.bar(x + width / 2, provenance, width, label="Provenance Construction")

    ax.set_title(f"Processing Time ({task_type})")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Mean Time (Seconds)")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=45, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_distance_threshold_sweep():
    sweep_path = Path("data/analysis-8b/distance_threshold_sweep.csv")

    if not sweep_path.exists():
        print("Distance threshold sweep file not found.")
        return

    import pandas as pd
    sweep = pd.read_csv(sweep_path)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(sweep["threshold"], sweep["false_skip_rate"], marker="o", label="False Skip Rate")
    ax.plot(sweep["threshold"], sweep["false_recompute_rate"], marker="s", label="False Recompute Rate")
    ax.plot(sweep["threshold"], sweep["recompute_rate"], marker="^", linestyle="--", label="Recompute Rate")

    ax.axvline(0.1, color="gray", linestyle=":", label="Current Threshold (0.1)")

    ax.set_title("Distance Threshold Sensitivity")
    ax.set_xlabel("Distance Threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()

for task_type in ["boolean", "extraction"]:
    plot_false_skip_vs_recompute(task_type)
    plot_accuracy_vs_recompute(task_type)
    plot_invalidation_errors(task_type)
    plot_per_edit_tokens(task_type)
    plot_execution_time(task_type)

plot_extraction_f1()


time_b = {"Recompute Answer": [], "Compute Provenance": []}
llm_calls_b = {"Recompute Answer": [], "Compute Provenance": []}
tokens_b = {"Recompute Answer": [], "Compute Provenance": []}
accuracy_b = []
time_e = {"Recompute Answer": [], "Compute Provenance": []}
llm_calls_e = {"Recompute Answer": [], "Compute Provenance": []}
tokens_e = {"Recompute Answer": [], "Compute Provenance": []}
accuracy_e = []
for data in file_results:
    if data["task_type"] == "boolean":
        accuracy_b.append(data["accuracy"])
        llm_calls_b["Recompute Answer"].append(data["mean_incremental_llm_calls"])
        llm_calls_b["Compute Provenance"].append(data["mean_provenance_calls"])
        time_b["Recompute Answer"].append(data["mean_policy_decision_time_seconds"])
        time_b["Compute Provenance"].append(data["mean_provenance_time_seconds"])
        tokens_b["Recompute Answer"].append(data["mean_incremental_tokens"])
        tokens_b["Compute Provenance"].append(data["mean_provenance_tokens"])
    elif data["task_type"] == "extraction":
        accuracy_e.append(data["accuracy"])
        llm_calls_e["Recompute Answer"].append(data["mean_incremental_llm_calls"])
        llm_calls_e["Compute Provenance"].append(data["mean_provenance_calls"])
        time_e["Recompute Answer"].append(data["mean_policy_decision_time_seconds"])
        time_e["Compute Provenance"].append(data["mean_provenance_time_seconds"])
        tokens_e["Recompute Answer"].append(data["mean_incremental_tokens"])
        tokens_e["Compute Provenance"].append(data["mean_provenance_tokens"])

for i, policy in enumerate(policies):
    print(f"{policy}: accuracy {accuracy_b[i]}, llm_calls {llm_calls_b['Recompute Answer'][i]}")

width = 0.5
fig, ax = plt.subplots()
bottom = np.zeros(5)

for boolean, weight_count in llm_calls_b.items():
    p = ax.bar(policies, weight_count, width, label=boolean, bottom=bottom)
    bottom += weight_count

ax.set_title("LLM Calls Across Policies")
ax.set_xlabel("Policies")
ax.set_ylabel("Mean LLM Calls")
ax.legend(loc="upper right")
plt.xticks(rotation=45, ha='right')  # Aligns the end of the text with the tick mark
plt.tight_layout() 
plt.show()

plot_distance_threshold_sweep()