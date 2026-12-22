"""Verify saved evidence and, when present, the complete local source archive."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def score(records, prediction_key="pred_id"):
    tp, true_count, pred_count = [0] * 104, [0] * 104, [0] * 104
    invalid = 0
    for row in records:
        actual = int(row["true_id"])
        prediction = row[prediction_key]
        predicted = int(prediction) if prediction not in {"", "None", "null"} else -1
        true_count[actual] += 1
        if 0 <= predicted < 104:
            pred_count[predicted] += 1
            tp[actual] += int(predicted == actual)
        else:
            invalid += 1
    f1 = sum(2 * tp[k] / (true_count[k] + pred_count[k]) if true_count[k] + pred_count[k] else 0 for k in range(104)) / 104
    return {"images": len(records), "correct": sum(tp), "accuracy": sum(tp) / len(records), "macro_f1": f1, "invalid": invalid}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-archive", action="store_true", help="Check the tracked evidence without reading archived binaries.")
    parser.add_argument("--write-report", action="store_true", help="Save docs/verification.json.")
    args = parser.parse_args()
    report = {"checks": {}, "errors": [], "scope": "Artifact and saved notebook-output verification; execution scope is recorded separately in docs/notebook-execution.json."}
    errors = report["errors"]
    notebook_results = []
    for path in sorted((ROOT / "Notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text())
        assert notebook.get("nbformat") == 4, path.name
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            # These notebooks contain ordinary Python code, not shell magics.
            try:
                ast.parse(source)
            except SyntaxError as exc:
                errors.append(f"Notebook syntax: {path.name} cell {i}: {exc}")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    errors.append(f"Notebook error output: {path.name} cell {i}")
        notebook_results.append({"file": path.name, "cells": len(notebook["cells"]), "cells_with_outputs": sum(bool(c.get("outputs")) for c in notebook["cells"])})
    if len(notebook_results) != 8:
        errors.append("Expected eight canonical notebooks")
    report["checks"]["notebooks"] = notebook_results

    execution_path = ROOT / "docs/notebook-execution.json"
    if execution_path.exists():
        execution = json.loads(execution_path.read_text())
        report["checks"]["notebook_execution"] = execution
        for item in notebook_results:
            record = execution["notebooks"].get(item["file"])
            if not record or not record["executed_cells"] or not item["cells_with_outputs"]:
                errors.append(f"Missing notebook execution evidence: {item['file']}")

    metrics = []
    reference_labels = None
    for row in load_csv(ROOT / "results/evaluation/test_metrics.csv"):
        predictions = load_csv(ROOT / "results/evaluation" / f'test_predictions_{row["model"]}.csv')
        actual = score(predictions)
        labels = [(r["zip_member"], r["true_id"]) for r in predictions]
        if reference_labels is None:
            reference_labels = labels
        elif reference_labels != labels:
            errors.append(f'Inconsistent test order/labels: {row["model"]}')
        if actual["images"] != 3712 or abs(actual["accuracy"] - float(row["test_accuracy"])) > 1e-10 or abs(actual["macro_f1"] - float(row["test_macro_f1"])) > 1e-10:
            errors.append(f'Metric mismatch: {row["model"]}')
        metrics.append({"model": row["model"], **actual})
    qwen = score(load_csv(ROOT / "results/qwen_vl/test_predictions.csv"), "parsed_id")
    qref = json.loads((ROOT / "results/qwen_vl/test_metrics.json").read_text())
    for key in ["accuracy", "macro_f1"]:
        if abs(qwen[key] - qref[key]) > 1e-10:
            errors.append(f"Qwen metric mismatch: {key}")
    if qwen["invalid"] != qref["invalid_count"]:
        errors.append("Qwen invalid count mismatch")
    report["checks"]["test_metrics_recomputed"] = metrics + [{"model": "qwen_vl", **qwen}]

    train = load_csv(ROOT / "data/splits/train_ids.csv")
    val = load_csv(ROOT / "data/splits/val_ids.csv")
    assert len(train) == 10202 and len(val) == 2551
    assert not {r["zip_member"] for r in train} & {r["zip_member"] for r in val}
    assert not {r["rgb_sha256"] for r in train} & {r["rgb_sha256"] for r in val}
    assert len({r["class_id"] for r in train}) == len({r["class_id"] for r in val}) == 104
    report["checks"]["split_integrity"] = {"train": len(train), "validation": len(val), "classes_in_each": 104, "overlapping_ids": 0, "overlapping_exact_pixel_hashes": 0}

    examples = json.loads((ROOT / "docs/cleaning-examples.json").read_text())
    duplicate_audit = {r["zip_member"]: r for r in load_csv(ROOT / "data/data_profile/duplicate_training_images.csv")}
    train_ids, val_ids = {r["zip_member"] for r in train}, {r["zip_member"] for r in val}
    for example in examples:
        split_ids = train_ids if example["assigned_split"] == "Training" else val_ids
        for member in example["source_members"]:
            assert member in split_ids
            assert duplicate_audit[member]["rgb_sha256"] == example["rgb_sha256"]
        for image, digest in zip(example["images"], example["source_file_sha256"]):
            assert hashlib.sha256((ROOT / image).read_bytes()).hexdigest() == digest
    report["checks"]["cleaning_examples"] = {"real_duplicate_groups": len(examples), "original_png_files_verified": sum(len(e["images"]) for e in examples), "audit_membership_and_same_split": True}

    links = 0
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
        for raw in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            if raw.startswith(("https://", "http://", "#", "mailto:")):
                continue
            destination = (path.parent / unquote(raw.split("#")[0].strip("<>"))).resolve()
            links += 1
            if not destination.exists() and not (args.write_report and destination == ROOT / "docs/verification.json"):
                errors.append(f"Broken link in {path.relative_to(ROOT)}: {raw}")
    report["checks"]["relative_links"] = links

    manifest_path = ROOT / "docs/source-manifest.json"
    if (ROOT / "archive/drive").exists() and not args.skip_archive:
        manifest = json.loads(manifest_path.read_text())
        inventory = json.loads((ROOT / "docs/drive-inventory.json").read_text())["entries"]
        assert {(e["id"], e["source_relative_path"]) for e in manifest} == {(e["id"], e["source_relative_path"]) for e in inventory if not e["is_folder"]}
        verified, total_bytes = 0, 0
        for entry in manifest:
            path = ROOT / entry["destination"]
            if entry.get("is_shortcut"):
                if not path.is_symlink() or not path.exists():
                    errors.append(f"Unresolved shortcut: {entry['destination']}")
                continue
            if not path.is_file():
                errors.append(f"Missing archive file: {entry['destination']}")
                continue
            if path.stat().st_size != entry["size_bytes"]:
                errors.append(f"Size mismatch: {entry['destination']}")
                continue
            md5, sha = hashlib.md5(), hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    md5.update(block)
                    sha.update(block)
            if entry.get("provider_md5") and md5.hexdigest() != entry["provider_md5"]:
                errors.append(f"Provider MD5 mismatch: {entry['destination']}")
            if entry.get("sha256") and sha.hexdigest() != entry["sha256"]:
                errors.append(f"Local SHA256 mismatch: {entry['destination']}")
            verified += 1
            total_bytes += path.stat().st_size
        report["checks"]["drive_archive"] = {"verified_files": verified, "bytes": total_bytes, "shortcut_entries": sum(e.get("is_shortcut", False) for e in manifest)}
        originals = json.loads((ROOT / "docs/local-source-manifest.json").read_text())
        for entry in originals:
            path = ROOT / entry["preserved_destination"]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                errors.append(f"Local original not preserved: {entry['relative_path']}")
        report["checks"]["local_source_files"] = len(originals)
    else:
        report["checks"]["drive_archive"] = "Not checked: archive absent or --skip-archive selected."

    if (ROOT / ".git").exists():
        result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, check=True)
        candidates = [x for x in result.stdout.decode().split("\0") if x]
        forbidden = [p for p in candidates if p.startswith("archive/") or Path(p).suffix in {".pt", ".pth", ".zip", ".npy", ".npz"}]
        oversized = [p for p in candidates if (ROOT / p).is_file() and (ROOT / p).stat().st_size > 100 * 1024 * 1024]
        if forbidden or oversized:
            errors.append(f"Unsuitable Git candidates: {forbidden + oversized}")
        report["checks"]["git_candidates"] = {"files": len(candidates), "bytes": sum((ROOT / p).stat().st_size for p in candidates if (ROOT / p).is_file()), "forbidden": forbidden, "over_100_mib": oversized}
    report["passed"] = not errors
    if args.write_report:
        (ROOT / "docs/verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
