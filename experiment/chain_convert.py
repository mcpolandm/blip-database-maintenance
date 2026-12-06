
import json
from pathlib import Path


INPUT_DIR = Path("data/synthetic_chains")
OUTPUT_DIR = Path("data/synthetic_pairs")


def make_pair_id(chain_id, version_old, version_new):
    return f"{chain_id}_{version_old}_{version_new}"


def convert_chain(chain):
    versions = {v["version_no"]: v for v in chain["versions"]}
    converted = []

    for step_idx, step in enumerate(chain["steps"]):
        old_version_no = step["version_old"]
        new_version_no = step["version_new"]

        if old_version_no not in versions or new_version_no not in versions:
            raise ValueError(
                f"{chain.get('chain_id')}: missing version "
                f"{old_version_no} or {new_version_no}"
            )

        old_version = versions[old_version_no]
        new_version = versions[new_version_no]

        # Keep the same task fields as the normal pair format.
        tasks = []
        for task in chain["tasks"]:
            converted_task = {
                "task_id": task["task_id"],
                "type": task["type"],
                "prompt": task["prompt"],
            }

            # Preserve manually supplied answer labels when present.
            meta = task.get("meta", {})
            if "expected_old" in meta or "expected_new" in meta:
                converted_task["meta"] = {
                    "expected_old": meta.get("expected_old"),
                    "expected_new": meta.get("expected_new"),
                }

            tasks.append(converted_task)

        pair = {
            "pair_id": make_pair_id(
                chain["chain_id"],
                old_version_no,
                new_version_no,
            ),
            "sentences_old": old_version["sentences"],
            "alignment": step["alignment"],
            "document_old": old_version["document"],
            "document_new": new_version["document"],
            "tasks": tasks,
        }

        converted.append(pair)

    return converted


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(INPUT_DIR.glob("*.json"))
    if not input_files:
        raise FileNotFoundError(f"No JSON files found in {INPUT_DIR}")

    converted_count = 0

    for input_file in input_files:
        with input_file.open("r", encoding="utf-8") as f:
            chain = json.load(f)

        pairs = convert_chain(chain)

        for pair in pairs:
            output_file = OUTPUT_DIR / f"{pair['pair_id']}.json"
            with output_file.open("w", encoding="utf-8") as f:
                json.dump(pair, f, indent=2, ensure_ascii=False)

            converted_count += 1
            print(f"Created {output_file}")

    print(f"\nConverted {len(input_files)} chains into {converted_count} pairs.")


if __name__ == "__main__":
    main()
