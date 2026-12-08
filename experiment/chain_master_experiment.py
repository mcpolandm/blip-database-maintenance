from copy import deepcopy
import json
from pathlib import Path
import time

from blip.cache.disk import DiskCache
from blip.config import load_config
from blip.llm.client import LLMClient
from blip.pipeline import StrategySpec
from blip.rank.embedding import EmbeddingRanker

import blip_interface
import policies

POLICIES = ["recompute", "text_diff", "distance", "provenance", "provenance_aware"]

def load_chains(data_dir):
    chains = []

    for path in sorted(Path(data_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        versions = {
            version["version_no"]: version
            for version in data["versions"]
        }

        transitions = []

        for step_idx, step in enumerate(data["steps"]):
            old_no = step["version_old"]
            new_no = step["version_new"]

            if old_no not in versions or new_no not in versions:
                raise ValueError(
                    f"{path}: step {step_idx} references missing versions "
                    f"{old_no} -> {new_no}"
                )

            old_version = versions[old_no]
            new_version = versions[new_no]

            transition = {
                "pair_id": f"{data['chain_id']}_{old_no}_{new_no}",
                "chain_id": data["chain_id"],
                "step_idx": step_idx,
                "version_old": old_no,
                "version_new": new_no,
                "sentences_old": old_version["sentences"],
                "sentences_new": new_version["sentences"],
                "document_old": old_version["document"],
                "document_new": new_version["document"],
                "alignment": deepcopy(step["alignment"]),
                "edit_type": step.get("edit_type"),
                "editor_note": step.get("editor_note"),
                "noop_versions_skipped_before": step.get(
                    "noop_versions_skipped_before", 0
                ),
                "tasks": deepcopy(data["tasks"]),
            }

            transitions.append(transition)

        chains.append({
            "chain_id": data["chain_id"],
            "source_pair_id": data.get("source_pair_id"),
            "export_pair_id": data.get("export_pair_id"),
            "entry_id": data.get("entry_id"),
            "versions": data["versions"],
            "tasks": data["tasks"],
            "transitions": transitions,
        })

    return chains

def map_provenance(provenance, alignment):
    if provenance is None:
        return None

    arcs = alignment.get("arcs", [])

    # Build old-index -> new-index mapping.
    old_to_new = {arc["old"]: arc["new"] for arc in arcs}

    mapped = set()

    for idx in provenance:
        if idx not in old_to_new:
            return None
        mapped.add(old_to_new[idx])

    return mapped

def run_chain_task(chain, task, strategy, ranker, llm):
    transitions = chain["transitions"]
    first = transitions[0]

    old_answer, old_usage = blip_interface.get_answer(first["document_old"], task["prompt"], llm)
    print("Got old")
    start = time.perf_counter()
    provenance, provenance_usage = blip_interface.get_provenance(first, task["prompt"], old_answer, llm, strategy, ranker)
    elapsed = time.perf_counter() - start
    print("got prov")
    provenance_usage["wall_time_seconds"] = elapsed

    policy_states = {
        policy: {
            "answer": old_answer,
            "provenance": provenance,
        }
        for policy in POLICIES
    }

    results = []

    for transition in transitions:
        print(f"Processing transition {transition['version_old']} -> {transition['version_new']}")

        # Calculate the new answer once; it is shared by all policies.
        true_new_answer, new_usage = blip_interface.get_answer(transition["document_new"], task["prompt"], llm)
        print("Got new")

        policy_results = {}
        for policy in POLICIES:
            state = policy_states[policy]

            policy_results[policy] = policies.run_policy(policy, transition, task, state["answer"], state["provenance"], true_new_answer, new_usage)

        # Calculate provenance once if either provenance policy recomputes.
        needs_provenance = any(policy_results[p]["recomputed"] for p in ("provenance", "provenance_aware"))

        new_provenance = None
        new_provenance_usage = None

        if needs_provenance:
            new_pair = {
                "pair_id": transition["pair_id"],
                "source": transition.get("chain_id", transition["pair_id"]),
                "sentences_old": transition["sentences_new"],
                "alignment": {
                    "old_status": ["unchanged"] * len(transition["sentences_new"])
                }}
            start = time.perf_counter()
            new_provenance, new_provenance_usage = blip_interface.get_provenance(new_pair, task["prompt"], true_new_answer, llm, strategy, ranker)
            elapsed = time.perf_counter() - start
            print("Got new provenance")

        if new_provenance_usage is not None:
            new_provenance_usage["wall_time_seconds"] = elapsed

        # Update each policy's cached state.
        for policy in POLICIES:
            state = policy_states[policy]
            result = policy_results[policy]

            state["answer"] = result["answer"]

            if policy in ("provenance", "provenance_aware"):
                if result["recomputed"]:
                    state["provenance"] = new_provenance
                else:
                    state["provenance"] = map_provenance(state["provenance"], transition["alignment"])

                result["provenance_idxs"] = (sorted(state["provenance"]) if state["provenance"] is not None else None)

            results_usage = new_provenance_usage if (policy in ("provenance", "provenance_aware") and result["recomputed"]) else None

            result["provenance_usage"] = results_usage

        results.append({
            "step_idx": transition["step_idx"],
            "version_old": transition["version_old"],
            "version_new": transition["version_new"],
            "true_new_answer": true_new_answer,
            "new_usage": new_usage,
            "policies": policy_results,})

    return {
        "chain_id": chain["chain_id"],
        "task_id": task["task_id"],
        "task": task["prompt"],
        "task_type": task["type"],
        "initial_answer": old_answer,
        "initial_usage": old_usage,
        "initial_provenance": sorted(provenance) if provenance is not None else None,
        "initial_provenance_usage": provenance_usage,
        "transitions": results,
    }

def master():
    docs = load_chains(Path("data/chains_final"))

    cfg = load_config()
    llm = LLMClient(cfg)
    ranker = EmbeddingRanker(llm, cache=DiskCache(cfg.cache_dir),)
    strategy = StrategySpec(name="embedding_adaptive_exp", ranker="embedding", scan="adaptive", refine="exp", fastpath="refine",)
    print("Found documents and built BLIP initialization")

    for doc in docs:
        tasks = doc.get("tasks", [])
        results = {}
        if not tasks:
                raise ValueError(f"Pair {doc['chain_id']} has no tasks.")
        
        for task in tasks:
            task_result = run_chain_task(doc, task, strategy, ranker, llm)
            results[task["task_id"]] = task_result

        output_path = Path("data/results-chain-8b") / f"{doc['chain_id']}.json"

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Saved results for {doc['chain_id']} to {output_path}")

if __name__ == "__main__":
    master()