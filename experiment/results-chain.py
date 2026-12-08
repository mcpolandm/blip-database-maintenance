
import csv
import json
import re
import statistics

from collections import defaultdict, Counter
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("data/results-chain-8b")
OUTPUT_DIR = Path("data/analysis-chain-8b")

NOT_FOUND_MARKERS = (
    "not_found",
    "not found",
    "i cannot find",
    "i can't find",
    "i cannot determine",
    "i can't determine",
    "i don't know",
    "unable to find",
    "unable to determine",
    "not available",
)

BOOLEAN_TASK_TYPES = {
    "boolean",
    "filter",
    "boolean_reasoning",
    "boolean_filter",
}

PROVENANCE_POLICIES = {"provenance", "provenance_aware"}

EXTRACTION_F1_THRESHOLD = 0.5

DISTANCE_THRESHOLDS = [
    0.0, 0.002, 0.005, 0.01, 0.015, 0.02,
    0.025, 0.03, 0.04, 0.05, 0.075, 0.1,
]


# --------------------------------------------------
# Answer normalization and comparison
# --------------------------------------------------

def is_not_found(answer):
    if answer is None:
        return True

    answer = str(answer).strip().lower()

    if not answer:
        return True

    return any(marker in answer for marker in NOT_FOUND_MARKERS)


def normalize_boolean(answer):
    """
    Classify Boolean answers as yes, no, or not_found.
    """

    if is_not_found(answer):
        return "not_found"

    answer = str(answer).strip().lower()

    match = re.match(r"^(yes|no)\b", answer)

    if match:
        return match.group(1)

    match = re.match(r"^(true|false)\b", answer)

    if match:
        return "yes" if match.group(1) == "true" else "no"

    return "not_found"


def normalize_extraction(answer):
    """
    Normalize an extraction answer for phrase comparison.
    """

    if is_not_found(answer):
        return "not_found"

    answer = str(answer).strip().casefold()

    # Remove punctuation while preserving word boundaries.
    answer = re.sub(r"[^\w\s]", " ", answer)

    # Normalize whitespace.
    return " ".join(answer.split())


def token_f1(predicted, expected):
    pred_tokens = re.findall(r"\b\w+\b", str(predicted).lower())
    expected_tokens = re.findall(r"\b\w+\b", str(expected).lower())

    if not pred_tokens and not expected_tokens:
        return 1.0

    if not pred_tokens or not expected_tokens:
        return 0.0

    overlap = sum(
        (Counter(pred_tokens) & Counter(expected_tokens)).values()
    )

    precision = overlap / len(pred_tokens)
    recall = overlap / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def normalize_answer(answer, task_type):
    if task_type in BOOLEAN_TASK_TYPES:
        return normalize_boolean(answer)

    if task_type == "extraction":
        return normalize_extraction(answer)

    raise ValueError(f"Unknown task type: {task_type}")


def answers_match(predicted, expected, task_type):
    predicted_normalized = normalize_answer(predicted, task_type)
    expected_normalized = normalize_answer(expected, task_type)

    if task_type in BOOLEAN_TASK_TYPES:
        return predicted_normalized == expected_normalized

    if (
        predicted_normalized == "not_found"
        or expected_normalized == "not_found"
    ):
        return predicted_normalized == expected_normalized

    return (
        token_f1(predicted, expected)
        >= EXTRACTION_F1_THRESHOLD
    )


# --------------------------------------------------
# Usage and cost extraction
# --------------------------------------------------

def get_usage_totals(usage_data):
    """
    Accept either:
      - A single usage dictionary
      - A list of usage dictionaries
      - None

    Return aggregated token counts.
    """

    if isinstance(usage_data, dict):
        usage_data = [usage_data]

    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
    }

    for usage in usage_data or []:
        if not isinstance(usage, dict):
            continue

        for key in totals:
            totals[key] += usage.get(key, 0) or 0

    totals["total_tokens"] = (
        totals["prompt_tokens"] + totals["completion_tokens"]
    )

    return totals


def get_call_count(usage_data):
    if not isinstance(usage_data, dict):
        return 0

    return usage_data.get("llm_calls") or 0


def get_cost(record, transition, policy_name, policy_result, first_transition):
    """
    Calculate costs for one task-policy-transition result.

    Initial answer:
        Shared setup cost, counted once per task-policy chain.

    Initial provenance:
        Setup cost for provenance-based policies, counted once.

    Recompute:
        Policy-triggered answer recomputation for this transition.

    Provenance:
        Policy-triggered provenance generation for this transition.

    Oracle answer:
        The true new answer is generated for evaluation and reported
        separately. It is not counted as a policy recomputation.
    """

    # --------------------------------------------------
    # Initial answer setup
    # --------------------------------------------------

    initial_answer_usage = record.get("initial_usage") or {}

    initial_answer_tokens = get_usage_totals(
        initial_answer_usage.get("usage", {})
    )

    initial_answer_calls = get_call_count(initial_answer_usage)

    # --------------------------------------------------
    # Initial provenance setup
    # --------------------------------------------------

    initial_provenance_usage = (
        record.get("initial_provenance_usage") or {}
    )

    initial_provenance_tokens = get_usage_totals(
        initial_provenance_usage.get("usage", [])
    )

    initial_provenance_calls = get_call_count(
        initial_provenance_usage
    )

    initial_provenance_time = (
        initial_provenance_usage.get("wall_time_seconds", 0) or 0
    )

    # --------------------------------------------------
    # Count initial setup only on the first transition
    # --------------------------------------------------

    setup_answer_calls = (
        initial_answer_calls if first_transition else 0
    )

    setup_answer_tokens = (
        initial_answer_tokens
        if first_transition
        else get_usage_totals({})
    )

    include_initial_provenance = (
        first_transition
        and policy_name in PROVENANCE_POLICIES
    )

    setup_provenance_calls = (
        initial_provenance_calls
        if include_initial_provenance
        else 0
    )

    setup_provenance_tokens = (
        initial_provenance_tokens
        if include_initial_provenance
        else get_usage_totals({})
    )

    setup_calls = setup_answer_calls + setup_provenance_calls

    setup_tokens = {
        key: (
            setup_answer_tokens[key]
            + setup_provenance_tokens[key]
        )
        for key in setup_answer_tokens
    }

    setup_tokens["total_tokens"] = (
        setup_tokens["prompt_tokens"]
        + setup_tokens["completion_tokens"]
    )

    # --------------------------------------------------
    # Policy-triggered answer recomputation
    # --------------------------------------------------

    answer_usage = policy_result.get("usage") or {}

    answer_tokens = get_usage_totals(
        answer_usage.get("usage", {})
    )

    answer_calls = get_call_count(answer_usage)

    # --------------------------------------------------
    # Policy-triggered provenance generation
    # --------------------------------------------------

    provenance_usage = (
        policy_result.get("provenance_usage") or {}
    )

    provenance_tokens = get_usage_totals(
        provenance_usage.get("usage", [])
    )

    provenance_calls = get_call_count(provenance_usage)

    provenance_time = (
        provenance_usage.get("wall_time_seconds", 0) or 0
    )

    # --------------------------------------------------
    # Oracle answer generation (reported separately)
    # --------------------------------------------------

    oracle_usage = transition.get("new_usage") or {}

    oracle_tokens = get_usage_totals(
        oracle_usage.get("usage", {})
    )

    oracle_calls = get_call_count(oracle_usage)

    # --------------------------------------------------
    # Lifecycle cost
    # --------------------------------------------------

    lifecycle_calls = (
        setup_calls
        + answer_calls
        + provenance_calls
    )

    lifecycle_tokens = {
        key: (
            setup_tokens[key]
            + answer_tokens[key]
            + provenance_tokens[key]
        )
        for key in setup_tokens
    }

    lifecycle_tokens["total_tokens"] = (
        lifecycle_tokens["prompt_tokens"]
        + lifecycle_tokens["completion_tokens"]
    )

    # Per-edit costs exclude initial setup.
    per_edit_calls = answer_calls + provenance_calls

    per_edit_tokens = {
        key: answer_tokens[key] + provenance_tokens[key]
        for key in answer_tokens
    }

    per_edit_tokens["total_tokens"] = (
        per_edit_tokens["prompt_tokens"]
        + per_edit_tokens["completion_tokens"]
    )

    # Total provenance cost includes initial setup on first transition.
    total_provenance_calls = (
        setup_provenance_calls + provenance_calls
    )

    total_provenance_tokens = {
        key: (
            setup_provenance_tokens[key]
            + provenance_tokens[key]
        )
        for key in provenance_tokens
    }

    total_provenance_tokens["total_tokens"] = (
        total_provenance_tokens["prompt_tokens"]
        + total_provenance_tokens["completion_tokens"]
    )

    total_provenance_time = (
        provenance_time
        + (
            initial_provenance_time
            if include_initial_provenance
            else 0
        )
    )

    return {
        "old_answer_calls": setup_answer_calls,
        "old_answer_prompt_tokens": setup_answer_tokens["prompt_tokens"],
        "old_answer_completion_tokens": setup_answer_tokens["completion_tokens"],
        "old_answer_cached_tokens": setup_answer_tokens["cached_tokens"],
        "old_answer_total_tokens": setup_answer_tokens["total_tokens"],

        "oracle_new_answer_calls": oracle_calls,
        "oracle_new_answer_prompt_tokens": oracle_tokens["prompt_tokens"],
        "oracle_new_answer_completion_tokens": oracle_tokens["completion_tokens"],
        "oracle_new_answer_cached_tokens": oracle_tokens["cached_tokens"],
        "oracle_new_answer_total_tokens": oracle_tokens["total_tokens"],

        "recompute_calls": answer_calls,
        "recompute_prompt_tokens": answer_tokens["prompt_tokens"],
        "recompute_completion_tokens": answer_tokens["completion_tokens"],
        "recompute_cached_tokens": answer_tokens["cached_tokens"],
        "recompute_total_tokens": answer_tokens["total_tokens"],

        "provenance_calls": total_provenance_calls,
        "provenance_prompt_tokens": total_provenance_tokens["prompt_tokens"],
        "provenance_completion_tokens": total_provenance_tokens["completion_tokens"],
        "provenance_cached_tokens": total_provenance_tokens["cached_tokens"],
        "provenance_total_tokens": total_provenance_tokens["total_tokens"],
        "provenance_time_seconds": total_provenance_time,

        "one_time_setup_calls": setup_calls,
        "one_time_setup_prompt_tokens": setup_tokens["prompt_tokens"],
        "one_time_setup_completion_tokens": setup_tokens["completion_tokens"],
        "one_time_setup_cached_tokens": setup_tokens["cached_tokens"],
        "one_time_setup_total_tokens": setup_tokens["total_tokens"],

        "per_edit_llm_calls": per_edit_calls,
        "per_edit_prompt_tokens": per_edit_tokens["prompt_tokens"],
        "per_edit_completion_tokens": per_edit_tokens["completion_tokens"],
        "per_edit_cached_tokens": per_edit_tokens["cached_tokens"],
        "per_edit_total_tokens": per_edit_tokens["total_tokens"],

        "lifecycle_llm_calls": lifecycle_calls,
        "lifecycle_prompt_tokens": lifecycle_tokens["prompt_tokens"],
        "lifecycle_completion_tokens": lifecycle_tokens["completion_tokens"],
        "lifecycle_cached_tokens": lifecycle_tokens["cached_tokens"],
        "lifecycle_total_tokens": lifecycle_tokens["total_tokens"],
    }


# --------------------------------------------------
# Load results
# --------------------------------------------------

def load_results():
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(
            f"Results directory not found: {RESULTS_DIR}"
        )

    paths = sorted(RESULTS_DIR.glob("*.json"))

    if not paths:
        raise FileNotFoundError(
            f"No JSON result files found in {RESULTS_DIR}"
        )

    records = []

    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            file_results = json.load(f)

        for task_result in file_results.values():
            task_result["_source_file"] = path.name
            records.append(task_result)

    print(
        f"Loaded {len(records)} task results from {len(paths)} files."
    )

    return records


# --------------------------------------------------
# Per-transition analysis
# --------------------------------------------------

def analyze_results(records):
    """
    Create one row per task-policy-transition combination.

    Ground-truth answers are carried forward across transitions
    to determine whether the answer actually changed.

    Each policy's own cached answer is also carried forward.
    """

    rows = []

    for record in records:
        task_type = record["task_type"]
        transitions = record.get("transitions", [])

        if not transitions:
            continue

        previous_true_answer = record["initial_answer"]

        previous_policy_answers = {
            policy: record["initial_answer"]
            for policy in transitions[0]["policies"]
        }

        for transition_index, transition in enumerate(transitions):
            true_new_answer = transition["true_new_answer"]

            # Did the correct answer change from the previous version?
            answer_changed = not answers_match(
                previous_true_answer,
                true_new_answer,
                task_type,
            )

            for policy_name, policy_result in transition["policies"].items():
                cached_old_answer = previous_policy_answers[policy_name]
                predicted_answer = policy_result["answer"]

                predicted_normalized = normalize_answer(
                    predicted_answer,
                    task_type,
                )

                expected_normalized = normalize_answer(
                    true_new_answer,
                    task_type,
                )

                recomputed = policy_result["recomputed"]

                false_skip = answer_changed and not recomputed
                false_recompute = not answer_changed and recomputed

                extraction_f1 = (
                    token_f1(predicted_answer, true_new_answer)
                    if task_type == "extraction"
                    else None
                )

                costs = get_cost(
                    record,
                    transition,
                    policy_name,
                    policy_result,
                    first_transition=(transition_index == 0),
                )

                row = {
                    "source_file": record.get("_source_file"),
                    "chain_id": record["chain_id"],
                    "task_id": record["task_id"],
                    "task_type": task_type,
                    "policy": policy_name,

                    "step_idx": transition["step_idx"],
                    "version_old": transition["version_old"],
                    "version_new": transition["version_new"],

                    "cached_old_answer": cached_old_answer,
                    "previous_true_answer": previous_true_answer,
                    "true_new_answer": true_new_answer,
                    "predicted_answer": predicted_answer,

                    "normalized_expected": expected_normalized,
                    "normalized_predicted": predicted_normalized,

                    "provenance_available": (
                        policy_result.get("provenance_idxs") is not None
                        if policy_name in PROVENANCE_POLICIES
                        else None
                    ),

                    "answer_changed": answer_changed,
                    "false_skip": false_skip,
                    "false_recompute": false_recompute,

                    "extraction_token_f1": extraction_f1,

                    "correct": answers_match(
                        predicted_answer,
                        true_new_answer,
                        task_type,
                    ),

                    "recomputed": recomputed,
                    "reason": policy_result["reason"],
                    "distance": policy_result.get(
                        "normalized_distance"
                    ),

                    # This is policy decision time, not LLM generation time.
                    "policy_decision_time_seconds": (
                        policy_result.get("wall_time_seconds", 0) or 0
                    ),

                    **costs,
                }

                rows.append(row)

                # Carry this policy's result forward independently.
                previous_policy_answers[policy_name] = predicted_answer

            # Carry the ground-truth answer forward.
            previous_true_answer = true_new_answer

    return rows


# --------------------------------------------------
# Summary statistics: all transitions
# --------------------------------------------------

def safe_mean(values):
    return statistics.mean(values) if values else 0


def safe_median(values):
    return statistics.median(values) if values else 0


def summarize(rows):
    """
    Aggregate results across all transitions by task type and policy.
    """

    groups = defaultdict(list)

    for row in rows:
        groups[(row["task_type"], row["policy"])].append(row)

    summaries = []

    for (task_type, policy), group in sorted(groups.items()):
        n = len(group)

        changed_count = sum(r["answer_changed"] for r in group)
        unchanged_count = n - changed_count

        false_skip_count = sum(r["false_skip"] for r in group)
        false_recompute_count = sum(
            r["false_recompute"] for r in group
        )

        summary = {
            "task_type": task_type,
            "policy": policy,
            "task_count": n,

            "correct_count": sum(r["correct"] for r in group),
            "accuracy": safe_mean([r["correct"] for r in group]),

            "recomputed_count": sum(r["recomputed"] for r in group),
            "recompute_rate": safe_mean(
                [r["recomputed"] for r in group]
            ),

            "total_incremental_llm_calls": sum(
                r["per_edit_llm_calls"] for r in group
            ),
            "mean_incremental_llm_calls": safe_mean(
                [r["per_edit_llm_calls"] for r in group]
            ),

            "total_incremental_tokens": sum(
                r["per_edit_total_tokens"] for r in group
            ),
            "mean_incremental_tokens": safe_mean(
                [r["per_edit_total_tokens"] for r in group]
            ),

            "total_lifecycle_llm_calls": sum(
                r["lifecycle_llm_calls"] for r in group
            ),
            "mean_lifecycle_llm_calls": safe_mean(
                [r["lifecycle_llm_calls"] for r in group]
            ),

            "total_lifecycle_tokens": sum(
                r["lifecycle_total_tokens"] for r in group
            ),
            "mean_lifecycle_tokens": safe_mean(
                [r["lifecycle_total_tokens"] for r in group]
            ),

            "total_provenance_calls": sum(
                r["provenance_calls"] for r in group
            ),
            "mean_provenance_calls": safe_mean(
                [r["provenance_calls"] for r in group]
            ),

            "total_provenance_tokens": sum(
                r["provenance_total_tokens"] for r in group
            ),
            "mean_provenance_tokens": safe_mean(
                [r["provenance_total_tokens"] for r in group]
            ),

            "mean_policy_decision_time_seconds": safe_mean(
                [r["policy_decision_time_seconds"] for r in group]
            ),
            "median_policy_decision_time_seconds": safe_median(
                [r["policy_decision_time_seconds"] for r in group]
            ),

            "mean_provenance_time_seconds": safe_mean(
                [r["provenance_time_seconds"] for r in group]
            ),
            "median_provenance_time_seconds": safe_median(
                [r["provenance_time_seconds"] for r in group]
            ),

            "provenance_failure_count": sum(
                r["provenance_available"] is False for r in group
            ),

            "false_skip_count": false_skip_count,
            "false_skip_rate": (
                false_skip_count / changed_count
                if changed_count else 0
            ),

            "false_recompute_count": false_recompute_count,
            "false_recompute_rate": (
                false_recompute_count / unchanged_count
                if unchanged_count else 0
            ),

            "mean_extraction_token_f1": safe_mean([
                r["extraction_token_f1"]
                for r in group
                if r["extraction_token_f1"] is not None
            ]),
        }

        summaries.append(summary)

    return summaries


# --------------------------------------------------
# Chain-level analysis
# --------------------------------------------------

def summarize_chains(rows):
    """
    Combine all transitions belonging to one document chain and task.

    Each output row represents one policy maintaining one task's
    answer across the complete revision history of a document.
    """

    groups = defaultdict(list)

    for row in rows:
        key = (
            row["chain_id"],
            row["task_id"],
            row["task_type"],
            row["policy"],
        )

        groups[key].append(row)

    summaries = []

    for (chain_id, task_id, task_type, policy), group in sorted(groups.items()):
        group = sorted(group, key=lambda r: r["step_idx"])

        n = len(group)

        changed_count = sum(r["answer_changed"] for r in group)
        unchanged_count = n - changed_count

        false_skip_count = sum(r["false_skip"] for r in group)
        false_recompute_count = sum(
            r["false_recompute"] for r in group
        )

        incorrect_rows = [
            r for r in group
            if not r["correct"]
        ]

        first_failure = (
            incorrect_rows[0]["step_idx"]
            if incorrect_rows
            else None
        )

        final_transition = group[-1]

        summary = {
            "chain_id": chain_id,
            "task_id": task_id,
            "task_type": task_type,
            "policy": policy,

            "transition_count": n,

            # Accuracy across the entire revision history.
            "correct_transition_count": sum(
                r["correct"] for r in group
            ),
            "incorrect_transition_count": len(incorrect_rows),
            "overall_accuracy": safe_mean(
                [r["correct"] for r in group]
            ),

            # State after the final revision.
            "final_correct": final_transition["correct"],
            "final_answer": final_transition["predicted_answer"],
            "final_true_answer": final_transition["true_new_answer"],

            # Maintenance behavior.
            "recomputed_count": sum(
                r["recomputed"] for r in group
            ),
            "recompute_rate": safe_mean(
                [r["recomputed"] for r in group]
            ),

            "answer_changed_count": changed_count,
            "answer_unchanged_count": unchanged_count,

            "false_skip_count": false_skip_count,
            "false_skip_rate": (
                false_skip_count / changed_count
                if changed_count else 0
            ),

            "false_recompute_count": false_recompute_count,
            "false_recompute_rate": (
                false_recompute_count / unchanged_count
                if unchanged_count else 0
            ),

            # How often and when the policy was stale.
            "stale_transition_count": len(incorrect_rows),
            "stale_transition_rate": (
                len(incorrect_rows) / n if n else 0
            ),
            "first_failure_step": first_failure,

            # Cumulative costs across the complete chain.
            "total_incremental_llm_calls": sum(
                r["per_edit_llm_calls"] for r in group
            ),
            "total_incremental_tokens": sum(
                r["per_edit_total_tokens"] for r in group
            ),

            "total_lifecycle_llm_calls": sum(
                r["lifecycle_llm_calls"] for r in group
            ),
            "total_lifecycle_tokens": sum(
                r["lifecycle_total_tokens"] for r in group
            ),

            "total_provenance_calls": sum(
                r["provenance_calls"] for r in group
            ),
            "total_provenance_tokens": sum(
                r["provenance_total_tokens"] for r in group
            ),

            "total_provenance_time_seconds": sum(
                r["provenance_time_seconds"] for r in group
            ),
            "total_policy_decision_time_seconds": sum(
                r["policy_decision_time_seconds"] for r in group
            ),

            "provenance_failure_count": sum(
                r["provenance_available"] is False
                for r in group
            ),
        }

        summaries.append(summary)

    return summaries


# --------------------------------------------------
# Boolean confusion matrix
# --------------------------------------------------

def make_boolean_confusion(rows):
    """
    Produce a long-format confusion matrix.

    Each row represents an expected/predicted category pair
    for one policy.
    """

    counts = defaultdict(int)

    for row in rows:
        if row["task_type"] not in BOOLEAN_TASK_TYPES:
            continue

        key = (
            row["task_type"],
            row["policy"],
            row["normalized_expected"],
            row["normalized_predicted"],
        )

        counts[key] += 1

    output = []

    for key, count in sorted(counts.items()):
        task_type, policy, expected, predicted = key

        output.append({
            "task_type": task_type,
            "policy": policy,
            "expected": expected,
            "predicted": predicted,
            "count": count,
        })

    return output


# --------------------------------------------------
# Distance threshold sweep
# --------------------------------------------------

def sweep_distance_thresholds(rows):
    distance_rows = [
        r for r in rows
        if r["policy"] == "distance"
        and r.get("distance") is not None
    ]

    if not distance_rows:
        print("No distance values available for threshold sweep.")
        return []

    changed_count = sum(
        r["answer_changed"] for r in distance_rows
    )

    unchanged_count = len(distance_rows) - changed_count

    results = []

    for threshold in DISTANCE_THRESHOLDS:
        false_skips = 0
        false_recomputes = 0
        recomputed_count = 0
        correct_decisions = 0

        for row in distance_rows:
            recomputed = row["distance"] > threshold
            changed = row["answer_changed"]

            recomputed_count += recomputed
            false_skips += changed and not recomputed
            false_recomputes += not changed and recomputed
            correct_decisions += recomputed == changed

        results.append({
            "threshold": threshold,
            "n": len(distance_rows),
            "accuracy": correct_decisions / len(distance_rows),
            "recompute_rate": recomputed_count / len(distance_rows),

            "false_skip_rate": (
                false_skips / changed_count
                if changed_count else None
            ),

            "false_recompute_rate": (
                false_recomputes / unchanged_count
                if unchanged_count else None
            ),

            "false_skip_count": false_skips,
            "false_recompute_count": false_recomputes,
            "changed_count": changed_count,
            "unchanged_count": unchanged_count,
        })

    return results


# --------------------------------------------------
# Save results
# --------------------------------------------------

def save_csv(path, rows):
    if not rows:
        print(f"No rows to save to {path}")
        return

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_outputs(
    transition_rows,
    transition_summaries,
    chain_summaries,
    confusion,
    distance_sweep,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_csv(
        OUTPUT_DIR / "per_transition_results.csv",
        transition_rows,
    )

    save_csv(
        OUTPUT_DIR / "summary_by_policy.csv",
        transition_summaries,
    )

    save_csv(
        OUTPUT_DIR / "summary_by_chain.csv",
        chain_summaries,
    )

    save_csv(
        OUTPUT_DIR / "boolean_confusion_matrix.csv",
        confusion,
    )

    save_csv(
        OUTPUT_DIR / "distance_threshold_sweep.csv",
        distance_sweep,
    )

    with (OUTPUT_DIR / "summary.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            transition_summaries,
            f,
            indent=2,
            ensure_ascii=False,
        )

    with (OUTPUT_DIR / "chain_summary.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            chain_summaries,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nSaved analysis results:")
    print(f"  {OUTPUT_DIR / 'per_transition_results.csv'}")
    print(f"  {OUTPUT_DIR / 'summary_by_policy.csv'}")
    print(f"  {OUTPUT_DIR / 'summary_by_chain.csv'}")
    print(f"  {OUTPUT_DIR / 'boolean_confusion_matrix.csv'}")
    print(f"  {OUTPUT_DIR / 'distance_threshold_sweep.csv'}")
    print(f"  {OUTPUT_DIR / 'summary.json'}")
    print(f"  {OUTPUT_DIR / 'chain_summary.json'}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    records = load_results()

    per_task_rows = analyze_results(records)

    # Original transition-level statistics.
    summaries = summarize(per_task_rows)

    # One row per transition-policy combination.
    transition_rows = analyze_results(records)

    # Aggregate all transitions across chains by task type and policy.
    transition_summaries = summarize(transition_rows)

    # Aggregate all transitions within each individual chain and task.
    chain_summaries = summarize_chains(transition_rows)

    confusion = make_boolean_confusion(transition_rows)

    distance_sweep = sweep_distance_thresholds(transition_rows)

    save_outputs(
        transition_rows,
        transition_summaries,
        chain_summaries,
        confusion,
        distance_sweep,
    )

    print("\nSummary:")
    for summary in summaries:
        print(
            f"{summary['task_type']:12} "
            f"{summary['policy']:20} "
            f"Accuracy: {summary['accuracy']:.3f} "
            f"Recompute: {summary['recompute_rate']:.3f} "
            f"Incremental tokens/task: "
            f"{summary['mean_incremental_tokens']:.1f}"
        )


if __name__ == "__main__":
    main()