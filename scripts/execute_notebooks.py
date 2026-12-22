"""Execute the CPU discussion path and save genuine outputs in each notebook.

Use a Python environment with requirements-cnn.txt, nbclient and ipykernel.
The full training/generation switches in the notebooks stay disabled.
"""
from pathlib import Path
import argparse
import datetime
import importlib.metadata
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "notebook_runs"
if (RUNTIME / "packages").is_dir():
    sys.path.insert(0, str(RUNTIME / "packages"))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(RUNTIME / "packages"), os.environ.get("PYTHONPATH")]))
for name in ["matplotlib", "ipython", "jupyter/runtime", "jupyter/kernels/flower-cpu"]:
    (RUNTIME / name).mkdir(parents=True, exist_ok=True)
os.environ.update({
    "MPLCONFIGDIR": str(RUNTIME / "matplotlib"),
    "IPYTHONDIR": str(RUNTIME / "ipython"),
    "JUPYTER_RUNTIME_DIR": str(RUNTIME / "jupyter/runtime"),
    "JUPYTER_PATH": str(RUNTIME / "jupyter"),
    "FLOWER_PROJECT_ROOT": str(ROOT),
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
})
(RUNTIME / "jupyter/kernels/flower-cpu/kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Flower CPU discussion", "language": "python",
}))

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="Notebook names; default: all eight in order.")
    args = parser.parse_args()
    paths = [ROOT / "Notebooks" / name for name in args.names] if args.names else sorted((ROOT / "Notebooks").glob("*.ipynb"))
    manifest_path = ROOT / "docs/notebook-execution.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"notebooks": {}}
    manifest.update({"scope": "Real CPU data audit/preparation, model inspection, saved-result analysis, checkpoint hashes and custom-CNN 20-image inference. No new training, ImageNet-backbone inference or Qwen generation.",
                     "python": sys.version, "executable": sys.executable,
                     "packages": {name: importlib.metadata.version(name) for name in ["torch", "torchvision", "numpy", "pandas", "Pillow", "matplotlib", "nbclient", "ipykernel"]}})
    for path in paths:
        print("Executing", path.name, flush=True)
        notebook = nbformat.read(path, as_version=4)
        started = time.monotonic()
        client = NotebookClient(notebook, timeout=1200, kernel_name="flower-cpu", resources={"metadata": {"path": str(ROOT)}}, record_timing=True)
        try:
            client.execute()
        except Exception:
            nbformat.write(notebook, RUNTIME / (path.stem + ".failed.ipynb"))
            raise
        # GitHub/Colab use the portable standard kernel, not this local kernelspec.
        notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nbformat.write(notebook, path)
        result = {"completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "seconds": round(time.monotonic() - started, 2),
                  "executed_cells": sum(c.cell_type == "code" and c.execution_count is not None for c in notebook.cells),
                  "cells_with_outputs": sum(bool(c.get("outputs")) for c in notebook.cells),
                  "image_outputs": sum("image/png" in o.get("data", {}) for c in notebook.cells for o in c.get("outputs", [])),
                  "error_outputs": sum(o.output_type == "error" for c in notebook.cells for o in c.get("outputs", []))}
        manifest["notebooks"][path.name] = result
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
