# Notebook guide

The notebooks follow the organization of [AI-text-detection](https://github.com/ezzeldinmm/AI-text-detection/tree/main/Notebooks): numbered sections, brief explanations before code, separate settings/helpers/drivers, pandas tables, and plots beside comparisons. The original flower-model functions, losses, hyperparameters and selection rules are retained. This is a presentation refactor, not a new experiment.

## What to show in the discussion

| Notebook | Why it exists | What the saved CPU pass shows |
| --- | --- | --- |
| [00: inspection](../Notebooks/00_Inspect_Drive_Dataset.ipynb) | Discover bad inputs and identical content before splitting | Actual ZIP audit; training DataFrame, column types, missing-label checks, dimensions, duplicate rows and image pair |
| [01: preparation](../Notebooks/01_Prepare_Data.ipynb) | Give every model the same leakage-controlled inputs | Recomputed 10,202/2,551 split, no shared paths/pixel hashes, training-only RGB statistics, resize/augmentation examples and original-ID agreement |
| [02: custom CNN](../Notebooks/02_Custom_CNN.ipynb) | Learn flower features from scratch | Actual three/four-block model structure, parameter counts and tensor shapes; tables and charts from completed training logs |
| [02b: optional CNN](../Notebooks/02b_Custom_CNN_v2.ipynb) | Inspect a stronger regularized candidate | Candidate transforms, weighted loss and architecture; explicit note that no completed v2 result exists |
| [03: transfer learning](../Notebooks/03_Transfer_Learning.ipynb) | Adapt ImageNet features with fewer trained layers | Trainable-layer table from the actual helper, plus saved frozen/fine-tuning experiments and comparisons |
| [04: evaluation](../Notebooks/04_Evaluate.ipynb) | Compare selected models and explain their mistakes | Recomputed scores from saved predictions, six-system comparison, confusion matrix, actual wrong images, fusion weights and saved-probability fusion agreement |
| [05: Qwen-VL](../Notebooks/05_QwenVL.ipynb) | Compare zero-shot prompting with trained CNNs | Basic/constrained validation comparison, saved answers, rerun strict parser, rejected examples and recorded settings |
| [06: reproducibility](../Notebooks/06_Reproducibility_Check.ipynb) | Connect the reported result to exact model files | Recomputed checkpoint hashes and actual selected custom-CNN inference on the fixed 20 images; historical four-model report shown separately |

## Reading and running cells

GitHub displays `.ipynb` code, Markdown and saved outputs in order. Execution happens in Colab or Jupyter; GitHub's notebook page is a viewer. For the discussion, expand the numbered sections and show the table or plot immediately below its code.

Start with the notebook overview, then Setup and Settings. Definitions explain **how** a stage works; driver cells invoke it. The CPU path executes the data, architecture and analysis sections without retraining. A disabled GPU driver still receives an execution count when its `if` statement is evaluated, but its body does not run and has no new result. Tables labeled as saved runs are computed from historical CSV/JSON files.

Set only the relevant `RUN_*` switch to `True` when rerunning a full stage. The data ZIP, checkpoints and NumPy probability arrays stay outside Git and are available in the local archive / original Drive. See [Colab setup](COLAB.md) for paths and continuation prerequisites. Original notebook copies are preserved locally under `archive/notebooks-before-style/`.

## Local execution

Use an environment with `requirements-cnn.txt`, `nbformat`, `nbclient` and `ipykernel`, then run from the repository root:

```bash
python scripts/execute_notebooks.py
# Or rerun one notebook:
python scripts/execute_notebooks.py 04_Evaluate.ipynb
```

The script saves genuine outputs into each notebook and records timings/counts in [notebook-execution.json](notebook-execution.json). New data files, Jupyter runtime files and optional HTML previews go under ignored `notebook_runs/`. It does not change the preserved original artifacts.

`scripts/restyle_notebooks.py` is a one-time presentation builder from the preserved notebooks. Running it resets notebook outputs; rerun the execution script afterward if rebuilding intentionally.
