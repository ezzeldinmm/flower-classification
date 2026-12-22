"""Restyle the eight flower notebooks while retaining the original model code.

Style reference: ezzeldinmm/AI-text-detection, Notebooks/ on main.
The preserved pre-edit notebooks are the input, never the newly generated files.
"""
from pathlib import Path
import ast
import json
import re
import textwrap
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "archive/notebooks-before-style"
TARGET = ROOT / "Notebooks"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": textwrap.dedent(text).strip() + "\n"}


def code(text, tag="cpu", **metadata):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {"tags": [tag], **metadata}, "source": textwrap.dedent(text).strip() + "\n", "execution_count": None, "outputs": []}


COMMON = '''
import os, json, random, hashlib
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from IPython.display import display
from IPython import get_ipython

if Path.cwd().name.lower() == "notebooks":
    os.chdir("..")                         # work from the repository root
PROJECT_ROOT = Path(os.environ.get("FLOWER_PROJECT_ROOT", Path.cwd())).resolve()
ON_COLAB = "google.colab" in __import__("sys").modules
if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
else:
    drive = None

DRIVE_ROOT = Path("/content/drive/MyDrive/Deep_Learning_Project")
DATA_ZIP = Path(os.environ.get("FLOWER_DATA_ZIP",
    str(DRIVE_ROOT / "Copy of DL_Final_Project.zip" if ON_COLAB
        else PROJECT_ROOT / "data/Copy of DL_Final_Project.zip")))
DATA_ARTIFACTS = DRIVE_ROOT / "Working Outputs" if ON_COLAB else PROJECT_ROOT / "data"
SAVED_RUNS = DRIVE_ROOT / "Working Outputs/runs" if ON_COLAB else PROJECT_ROOT / "runs"
SAVED_OUTPUTS = DRIVE_ROOT / "Working Outputs" if ON_COLAB else PROJECT_ROOT / "results"
CHECKPOINT_DIR = DRIVE_ROOT / "Working Outputs" if ON_COLAB else PROJECT_ROOT / "checkpoints"
RUN_OUTPUTS = Path(os.environ.get("FLOWER_RUN_OUTPUTS",
    str(DRIVE_ROOT / "Notebook Runs" if ON_COLAB else PROJECT_ROOT / "notebook_runs")))
RUN_OUTPUTS.mkdir(parents=True, exist_ok=True)
INPUT_SPLIT_DIR = RUN_OUTPUTS / "splits" if (RUN_OUTPUTS / "splits/train_ids.csv").exists() else DATA_ARTIFACTS / "splits"
pd.set_option("display.max_colwidth", 85)
pd.set_option("display.max_rows", 24)
pd.set_option("display.width", 160)
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
print("Runtime:", "Colab" if ON_COLAB else "local Python")
print("Data ZIP:", DATA_ZIP.name, "| found:", DATA_ZIP.is_file())
print("Saved results:", SAVED_OUTPUTS)
print("New outputs:", RUN_OUTPUTS)
'''

FLAGS = '''
# The saved CPU outputs below are useful for the discussion.
# Turn on a full compute stage only when you intend to rerun it.
RUN_TRAINING = False
RUN_MODEL_INFERENCE = False
RUN_GENERATION = False
RUN_REPRODUCTION = False

pd.DataFrame({
    "stage": ["CNN training", "full CNN inference", "Qwen generation", "full reproduction"],
    "run_now": [RUN_TRAINING, RUN_MODEL_INFERENCE, RUN_GENERATION, RUN_REPRODUCTION],
})
'''

INTROS = {
"00": ("Data inspection: 104 flower classes", """This notebook checks the training images before any model is trained. It:
1. Opens the ZIP and maps numeric folders to flower names.
2. Counts the supplied train/test files without reading test image pixels.
3. Checks training image readability, dimensions and color mode.
4. Finds exact duplicate groups from decoded RGB pixels.
5. Saves the profile used by notebook 01 and shows the data as tables and images.

**Runtime:** CPU. The displayed audit is recomputed from the real archive."""),
"01": ("Data preparation: one fixed split for every model", """This notebook turns the audit into the inputs used by every CNN. It:
1. Loads the training-image DataFrame and checks its labels and paths.
2. Keeps exact duplicates together, then makes an 80/20 stratified train/validation split.
3. Checks that image IDs and duplicate fingerprints do not cross the boundary.
4. Resizes images, computes training-only normalization and demonstrates augmentation.
5. Saves the split IDs, class mapping and normalization.

**Runtime:** CPU. Run after notebook 00. The separate official test set is not used to build this split."""),
"02": ("Custom CNN trained from scratch", """Compares a CNN trained with randomly initialized weights. The code defines the image loader, three/four-block model, cross-entropy training loop, checkpointing and validation selection.

The original experiments compare augmentation, two learning rates and weight decay. A separate depth experiment adds a fourth convolutional block, followed by training through epoch 24. Selection uses validation macro-F1, not test accuracy.

**Runtime:** CPU for the data, model-shape check and saved-run comparisons. Set `RUN_TRAINING=True` for the training driver in a GPU runtime. The displayed training histories are loaded from completed runs."""),
"02b": ("Custom CNN v2: stronger augmentation and regularization", """An optional candidate that adds a stronger training transform, a deeper feature extractor, class-weighted cross-entropy, label smoothing and a learning-rate schedule.

This is an experiment source, not the model used in the final result. There is no completed v2 run in the saved final snapshot. We can inspect its layers and class weights on CPU; training and validation tuning remain explicit optional stages.

**Runtime:** CPU for inspection; GPU when `RUN_TRAINING=True`."""),
"03": ("Transfer learning: VGG-16, ResNet-18 and GoogLeNet", """Uses ImageNet weights and replaces each classification head with a 104-class layer.
1. Train the new head with the backbone frozen.
2. Fine-tune the last feature stage with a smaller learning rate.
3. Compare learning rate and weight decay on the same split.
4. Save every epoch and select a checkpoint on validation macro-F1.

**Runtime:** CPU for data checks, trainable-layer tables and saved comparisons. Set `RUN_TRAINING=True` to run the original training driver on a GPU. Frozen stages run for 3 epochs; fine-tuning variants run for 5."""),
"04": ("Evaluation and error analysis: the six final systems", """Reads the saved predictions and metrics of the four selected CNNs, their ensemble and zero-shot Qwen-VL. The CPU analysis recomputes scores, compares costs and examines errors.

The original model-loading, validation tuning, timed inference and fusion implementation is included below. Set `RUN_MODEL_INFERENCE=True` to recompute that full pipeline. Selection belongs on validation; test scores report the choices already made.

**Runtime:** CPU for the saved-prediction analysis. Full model inference needs the matching pretrained weights and is intended for a GPU."""),
"05": ("Qwen-VL: basic versus class-constrained prompting", """Uses `Qwen/Qwen2.5-VL-3B-Instruct` without flower-specific training. The basic prompt asks for a flower name; the constrained prompt lists the 104 allowed labels.

This notebook shows the real saved answers, applies the strict parser, compares validation prompts and reports the selected prompt's test result. Outputs outside the allowed class list count as wrong.

**Runtime:** CPU for parsing and saved-result analysis. Set `RUN_GENERATION=True` on a compatible GPU to load the quantized model and run the generation stages."""),
"06": ("Reproducibility: checkpoint hashes and prediction agreement", """Checks that the saved results can be connected to the selected checkpoint files.
1. Read the fixed split and original evaluation selections.
2. Inspect the original four-model reconstruction and 20-image reproduction code.
3. Recompute selected-file hashes locally.
4. Reload the custom CNN and compare its actual predictions on the fixed 20-image sample.
5. Read the saved four-model reproduction report with its scope stated explicitly.

**Runtime:** CPU for file checks and the custom-CNN sample. Set `RUN_REPRODUCTION=True` for the full four-model reproduction; that stage also needs the matching ImageNet backbone files."""),
}

HEADINGS = {
"00": [("Read the archive and class names", "The folder number is the target ID. We check the class list and file layout before opening training images."), ("Inspect training image quality", "Decode every training image, record its dimensions and compute an RGB fingerprint. Exact duplicates have the same dimensions and pixel content."), ("Save the audit and inspect examples", "Record unreadable images and duplicate groups instead of silently dropping rows. The class plot shows why macro-F1 is needed.")],
"01": [("Group duplicates and make the split", "Split whole duplicate groups, not individual rows. Stratification keeps class proportions close to the original training set."), ("Verify the ZIP and prepare image access", "Check the same training-member signature before reading images. Staging is a file-access optimization, not a change to the data."), ("Resize, normalize and augment", "Normalization statistics come from training only. Random crop and horizontal flip affect training views; validation uses a deterministic resize."), ("Save IDs and preprocessing settings", "Every model reads these files. Saving them avoids a different random split for each experiment.")],
"02": [("Load the fixed split and image batches", "Read the same IDs and class mapping as the other CNNs. The loader opens images on demand rather than holding the entire archive in memory."), ("The model and one training epoch", "Convolution learns local patterns, pooling reduces spatial size and global average pooling keeps the head small. Cross-entropy takes raw logits."), ("Checkpointing, timing and the training driver", "Save model, optimizer and random state after each epoch. The driver is disabled by default; the saved histories are inspected afterward."), ("Validation selection and depth comparison", "Choose the checkpoint using validation macro-F1. Continuation extends an existing run; it is not a new hyperparameter sweep.")],
"02b": [("Load the same saved split", "The optional candidate must use the same class mapping and data boundaries as the original CNN."), ("Stronger training transforms", "Crop, flip, rotate and perturb the training view; leave validation deterministic."), ("The v2 model and class-weighted loss", "Inspect the added capacity and regularization before deciding whether to train the candidate."), ("Training and resumable checkpoints", "The optional training driver saves each epoch and its learning rate."), ("Read a completed v2 history", "This section runs only after the candidate has produced its own checkpoint and epoch log."), ("Validation-only post-processing", "Compare plain and mirrored predictions, then tune the prior correction using validation only.")],
"03": [("Load the fixed data", "Use the same saved train/validation IDs. ImageNet models use their own normalization and input transforms."), ("Build the models and choose trainable layers", "Start with the new head, then open the last feature stage. Frozen BatchNorm statistics stay fixed."), ("Training, timing and checkpoint deltas", "Only the trainable layers need to be saved because the frozen weights are the public ImageNet weights."), ("Compare validation runs", "The full driver is optional. The following tables read the completed frozen and fine-tuning histories.")],
"04": [("Load the split and test manifest", "Check image IDs, class coverage and training-member fingerprints before evaluation."), ("Reconstruct the selected networks", "Rebuild the custom model from its configuration. Rebuild pretrained backbones with ImageNet weights before applying their saved layer deltas."), ("Validation predictions and post-processing", "The custom model can average a horizontal mirror and correct for class priors. Choose the setting on validation."), ("Timed test inference", "This is the full inference implementation; it is not rerun in the CPU discussion pass."), ("Combine CNN probabilities", "Equal average, weighted average, log-probability fusion and majority vote are compared on validation."), ("Confusions and per-class metrics", "Accuracy describes images overall. Per-class metrics reveal failures hidden by large classes."), ("Show correct and incorrect predictions", "Use actual and predicted labels to connect numeric errors to visible examples."), ("Save the final evaluation summary", "The optional recomputation writes to the separate notebook-run output folder.")],
"05": [("Load the fixed validation and test manifests", "Prompt comparison uses validation. The final prompt is fixed before scoring test."), ("Load Qwen-VL on a compatible GPU", "Quantization reduces memory use. The model-loading cell is disabled during the local CPU run."), ("Prompts and strict answer parsing", "Clean whitespace, case and edge punctuation, then accept only an exact allowed label."), ("Batched generation and resumable logs", "Keep raw generated answers as well as parsed labels so invalid outputs can be inspected."), ("Timing probe", "A small validation probe estimates runtime before starting full generation."), ("Basic prompt on validation", "Run the basic prompt without using test data to tune its wording."), ("Constrained prompt on validation", "Supply all 104 allowed labels and ask for exactly one."), ("Select the prompt on validation", "Compare macro-F1 first, then validation accuracy."), ("Evaluate the selected prompt on test", "Count invalid answers as wrong and report their rate separately."), ("Save model and resource details", "Record the model identifier, quantization, device, timing and memory alongside the result.")],
"06": [("Read the saved selection and data boundaries", "The reproduction sample is fixed; it is not used to select settings."), ("Rebuild the selected architectures", "The code matches notebook 04 so each checkpoint is interpreted in the same way."), ("Stage checkpoints and reproduce CNN probabilities", "The full four-model stage is optional. Hashes connect each local file to the saved run."), ("Reproduce the selected ensemble", "Use the already selected fusion rule and weights rather than searching again on test."), ("Write the artifact manifest and verdict", "The manifest records this reproduction's inputs and files, not a new training study.")],
}


def adapted(source, key):
    # Path changes affect new outputs only. Model/loss/checkpoint functions remain intact.
    source = re.sub(r'try:\n    from google\.colab import drive\nexcept ImportError:\n    drive = None\n\n?if drive is not None:\n    drive\.mount\("/content/drive"\)\n', '', source)
    source = source.replace('ARCHIVE_PATH = Path("/content/drive/MyDrive/Deep_Learning_Project/Copy of DL_Final_Project.zip")', 'ARCHIVE_PATH = DATA_ZIP')
    source = source.replace('OUTPUT_DIR = ARCHIVE_PATH.parent / "Working Outputs" / "data_profile"', 'OUTPUT_DIR = RUN_OUTPUTS / "data_profile"')
    source = source.replace('OUTPUT_DIR = ARCHIVE_PATH.parent / "Working Outputs"', 'OUTPUT_DIR = RUN_OUTPUTS')
    if key != "01":
        source = source.replace('SPLIT_DIR = OUTPUT_DIR / "splits"', 'SPLIT_DIR = INPUT_SPLIT_DIR')
    if key == "01":
        source = source.replace('PROFILE_DIR = OUTPUT_DIR / "data_profile"', 'PROFILE_DIR = RUN_OUTPUTS / "data_profile" if (RUN_OUTPUTS / "data_profile/dataset_profile.json").exists() else DATA_ARTIFACTS / "data_profile"')
    if key in {"04", "06"}:
        source = source.replace('RUN_ROOT = OUTPUT_DIR / "runs"', 'RUN_ROOT = CHECKPOINT_DIR / "runs"')
        source = source.replace('OUTPUT_DIR / "runs"', 'CHECKPOINT_DIR / "runs"')
    if key == "06":
        source = source.replace('EVAL_DIR = OUTPUT_DIR / "evaluation"', 'EVAL_DIR = SAVED_OUTPUTS / "evaluation"')
        source = source.replace('QWEN_DIR = OUTPUT_DIR / "qwen_vl"', 'QWEN_DIR = SAVED_OUTPUTS / "qwen_vl"')
    return source


def blocks(source, gate=None):
    """Split at Python statement boundaries; never split a function body."""
    parsed = ast.parse(source)
    lines = source.splitlines(keepends=True)
    result, buffer, previous, mode = [], [], 0, None
    def flush():
        nonlocal buffer
        if not buffer:
            return
        text = "".join(buffer).strip()
        if text:
            if mode == "run" and gate:
                text = f"if {gate}:\n" + textwrap.indent(text, "    ")
            result.append(code(text, "optional-compute" if mode == "run" and gate else "cpu"))
        buffer = []
    for node in parsed.body:
        end = node.end_lineno
        part = "".join(lines[previous:end])
        kind = "definition" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else "run"
        if buffer and (kind != mode or len("".join(buffer).splitlines()) + len(part.splitlines()) > (80 if kind == "definition" else 32)):
            flush()
        mode = kind
        buffer.append(part)
        previous = end
    flush()
    return result


def extra_heading(cells, number, title, explanation):
    cells.append(md(f"## {number}. {title}\n\n{explanation}"))


def extras(cells, key, number):
    if key == "00":
        extra_heading(cells, number, "Inspect the audit as DataFrames", "These rows come from the audit just executed above. Missing metadata values are checked; no images are silently deleted.")
        cells += [code('''
        df = pd.read_csv(OUTPUT_DIR / "training_images.csv")
        print(df.shape, "| training-image rows and metadata columns")
        display(df.head(8))
        df.info()
        '''), code('''
        checks = pd.DataFrame({
            "check": ["readable training images", "missing class labels", "unreadable images", "images in duplicate groups", "exact duplicate groups"],
            "count": [len(df), int(df.class_id.isna().sum()), summary["unreadable_training_images"],
                      int(df.duplicated("rgb_sha256", keep=False).sum()), summary["training_duplicate_groups"]],
        })
        checks
        '''), code('''
        duplicate_df = pd.read_csv(OUTPUT_DIR / "duplicate_training_images.csv")
        display(duplicate_df.head(8))
        pair = duplicate_df.groupby("rgb_sha256", sort=True).head(2).iloc[:2]
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        with ZipFile(DATA_ZIP) as archive:
            for ax, row in zip(axes, pair.itertuples()):
                with Image.open(BytesIO(archive.read(row.zip_member))) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_title(f"class {row.class_id}: same pixel fingerprint")
                ax.axis("off")
        plt.suptitle("An actual duplicate pair: retained together, not deleted")
        plt.tight_layout(); plt.show()
        ''')]
    elif key == "01":
        extra_heading(cells, number, "Read the saved split as a DataFrame", "The sample ID is the ZIP member path. Both splits contain all 104 classes, and duplicate pairs stay on one side.")
        cells += [code('''
        train_df = pd.read_csv(SPLIT_DIR / "train_ids.csv").assign(split="train")
        val_df = pd.read_csv(SPLIT_DIR / "val_ids.csv").assign(split="validation")
        split_df = pd.concat([train_df, val_df], ignore_index=True)
        display(split_df.head(8))
        display(split_df.groupby("split").agg(images=("zip_member", "size"), classes=("class_id", "nunique")))
        print("Shared image IDs:", len(set(train_df.zip_member) & set(val_df.zip_member)))
        print("Shared exact fingerprints:", len(set(train_df.rgb_sha256) & set(val_df.rgb_sha256)))
        '''), code('''
        norm = json.loads((SPLIT_DIR / "custom_cnn_normalization.json").read_text())
        pd.DataFrame({"channel": ["R", "G", "B"], "training_mean": norm["mean_rgb"], "training_std": norm["std_rgb"]})
        '''), code('''
        # Recompute versus the original saved IDs: preparation should reproduce the split.
        checks = []
        for name in ["train_ids.csv", "val_ids.csv"]:
            new = pd.read_csv(SPLIT_DIR / name)
            original = pd.read_csv(DATA_ARTIFACTS / "splits" / name)
            checks.append(dict(file=name, images=len(new), same_image_ids=new.zip_member.tolist() == original.zip_member.tolist()))
        pd.DataFrame(checks)
        ''')]
    elif key == "02":
        extra_heading(cells, number, "Check the model on an actual tensor", "This is a CPU forward pass with randomly initialized weights. It checks dimensions and parameter counts; it is not a trained accuracy measurement.")
        cells += [code('''
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        rows = []
        for deep in [False, True]:
            net = FlowerCNN(four_blocks=deep).eval()
            with torch.no_grad():
                logits = net(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
            rows.append(dict(blocks=4 if deep else 3, parameters=sum(p.numel() for p in net.parameters()), output_shape=str(tuple(logits.shape))))
        display(pd.DataFrame(rows))
        print(FlowerCNN(four_blocks=True))
        ''')]
        add_run_comparison(cells, "custom_cnn", number + 1)
    elif key == "02b":
        extra_heading(cells, number, "Inspect the optional candidate", "The model and class weights can be inspected without training. There is no saved v2 test result to add to the final comparison.")
        cells += [code('''
        print("Completed v2 run available:", (SAVED_RUNS / "custom_cnn/four_block_v2/best_checkpoint.json").is_file())
        print(FlowerCNNv2())
        pd.DataFrame({"setting": ["candidate", "final selected custom model", "v2 training rerun here"],
                      "value": ["four_block_v2", "four_block_continuation / epoch 24", RUN_TRAINING]})
        ''')]
    elif key == "03":
        extra_heading(cells, number, "Which layers are trainable?", "This table calls the actual layer-selection helper. It does not download or initialize ImageNet weights.")
        cells += [code('''
        rows = []
        for name in ["vgg16", "resnet18", "googlenet"]:
            for stage in ["frozen", "finetune"]:
                rows.append(dict(model=name, stage=stage, trainable_roots=", ".join(training_roots(name, stage))))
        pd.DataFrame(rows)
        ''')]
        add_run_comparison(cells, "transfer_learning", number + 1)
    elif key == "04":
        add_evaluation(cells, number)
    elif key == "05":
        add_qwen(cells, number)
    elif key == "06":
        add_reproduction(cells, number)


def add_run_comparison(cells, family, number):
    extra_heading(cells, number, "Compare the completed training runs", "The tables below are recomputed from saved epoch logs. They describe previous training runs; training was not rerun in this CPU discussion pass.")
    cells.append(code(f'''
    rows = []
    for path in sorted((SAVED_RUNS / "{family}").rglob("epochs.csv")):
        if path.parent.name == "smoke":
            continue
        history = pd.read_csv(path)
        config = json.loads((path.parent / "config.json").read_text())
        best = history.sort_values(["val_macro_f1", "val_loss", "epoch"], ascending=[False, True, True]).iloc[0]
        rows.append(dict(model=config.get("model", config.get("model_version")), run=path.parent.name,
                         lr=config["learning_rate"], weight_decay=config["weight_decay"],
                         best_epoch=int(best.epoch), val_accuracy=best.val_accuracy, val_macro_f1=best.val_macro_f1,
                         train_seconds=history.train_seconds.sum()))
    comparisons = pd.DataFrame(rows)
    display(comparisons.style.format({{"lr": "{{:.0e}}", "weight_decay": "{{:.0e}}", "val_accuracy": "{{:.4f}}", "val_macro_f1": "{{:.4f}}", "train_seconds": "{{:.1f}}"}}))
    '''))
    cells.append(code('''
    labels = comparisons.model + " / " + comparisons.run
    fig, ax = plt.subplots(figsize=(11, max(3.5, len(comparisons) * 0.38)))
    ax.barh(labels, comparisons.val_macro_f1, color="C0")
    ax.invert_yaxis(); ax.set(xlabel="validation macro-F1", title="Best epoch of each saved run")
    plt.tight_layout(); plt.show()
    '''))


def add_evaluation(cells, number):
    extra_heading(cells, number, "Overall test results from saved predictions", "Like the reference evaluation notebook, this section uses saved outputs and runs on CPU. Each system was already selected on validation.")
    cells += [code('''
    metric_df = pd.read_csv(SAVED_OUTPUTS / "evaluation/test_metrics.csv")
    qwen = json.loads((SAVED_OUTPUTS / "qwen_vl/test_metrics.json").read_text())
    overview = metric_df[["model", "test_accuracy", "test_macro_f1", "ms_per_image"]].copy()
    overview.loc[len(overview)] = ["qwen_vl", qwen["accuracy"], qwen["macro_f1"], qwen["ms_per_image"]]
    overview.set_index("model").style.format({"test_accuracy": "{:.4f}", "test_macro_f1": "{:.4f}", "ms_per_image": "{:.2f}"})
    '''), code('''
    predictions = {name: pd.read_csv(SAVED_OUTPUTS / "evaluation" / f"test_predictions_{name}.csv")
                   for name in metric_df.model}

    def score_saved(frame):
        actual = frame.true_id.to_numpy(dtype=int)
        predicted = frame.pred_id.to_numpy(dtype=int)
        cm = np.bincount(actual * 104 + predicted, minlength=104**2).reshape(104, 104)
        denominator = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * np.diag(cm), denominator, out=np.zeros(104, dtype=float), where=denominator > 0)
        return dict(accuracy=float(np.trace(cm) / cm.sum()), macro_f1=float(f1.mean()), correct=int(np.trace(cm)))

    rescored = pd.DataFrame({name: score_saved(frame) for name, frame in predictions.items()}).T
    display(rescored)
    for row in metric_df.itertuples():
        assert np.isclose(rescored.loc[row.model, "accuracy"], row.test_accuracy)
        assert np.isclose(rescored.loc[row.model, "macro_f1"], row.test_macro_f1)
    print("All five CNN/ensemble score rows match their saved prediction CSVs.")
    '''), code('''
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    overview.set_index("model")[["test_accuracy", "test_macro_f1"]].plot.bar(ax=axes[0], rot=25)
    axes[0].set(title="Final test comparison", ylabel="score", ylim=(0, 1))
    overview.set_index("model").ms_per_image.plot.bar(ax=axes[1], color="C2", rot=25)
    axes[1].set(title="Recorded inference cost", ylabel="milliseconds / image")
    plt.tight_layout(); plt.show()
    '''), md(f"## {number + 1}. Confusions and visible mistakes\n\nRows are true classes; columns are predicted classes. The examples use the saved final ensemble decisions."), code('''
    frame = predictions["ensemble"]
    cm = np.bincount((frame.true_id * 104 + frame.pred_id).to_numpy(dtype=int), minlength=104**2).reshape(104, 104)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set(xlabel="predicted class ID", ylabel="true class ID", title="Ensemble test confusion matrix")
    plt.colorbar(im, ax=ax); plt.tight_layout(); plt.show()
    display(pd.read_csv(SAVED_OUTPUTS / "evaluation/top_confused_pairs.csv").head(10))
    '''), code('''
    wrong = predictions["ensemble"].query("true_id != pred_id").head(6)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    with ZipFile(DATA_ZIP) as archive:
        for ax, row in zip(axes.flat, wrong.itertuples()):
            with Image.open(BytesIO(archive.read(row.zip_member))) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(f"{row.true_name} -> {row.pred_name}", fontsize=9); ax.axis("off")
    plt.suptitle("Actual incorrect test predictions; no model selection here")
    plt.tight_layout(); plt.show()
    '''), md(f"## {number + 2}. Ensemble rules\n\nWeighted probability fusion was selected on validation. The table reports other test scores without changing that choice."), code('''
    fusion = pd.read_csv(SAVED_OUTPUTS / "evaluation/ensemble_metrics.csv")
    display(fusion.style.format({c: "{:.4f}" for c in ["val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"]}))
    choice = json.loads((SAVED_OUTPUTS / "evaluation/ensemble_selected.json").read_text())
    weights = pd.Series(choice["member_val_macro_f1_weights"], name="validation_macro_f1")
    display(weights.to_frame().assign(normalized_weight=weights / weights.sum()))
    print("Selected on validation:", choice["selected_scheme"])
    '''), code('''
    # Recompute the selected fusion from saved member probabilities, without rerunning CNN inference.
    names = list(choice["member_val_macro_f1_weights"])
    probability_paths = [SAVED_OUTPUTS / "evaluation" / f"test_probs_{name}.npy" for name in names]
    if all(path.is_file() for path in probability_paths):
        stacked = np.stack([np.load(path) for path in probability_paths])
        combined = np.average(stacked, axis=0, weights=weights.loc[names].to_numpy())
        match = combined.argmax(1) == predictions["ensemble"].pred_id.to_numpy()
        print("Recomputed ensemble agreement:", int(match.sum()), "/", len(match))
        assert match.all()
    else:
        print("Probability arrays are external artifacts; the CSV score checks above still run.")
    ''')]


def add_qwen(cells, number):
    extra_heading(cells, number, "Compare the saved prompt runs", "These are the actual prior generation results. The CPU pass reads answers and reruns the parser; it does not claim to generate new Qwen answers.")
    cells += [code('''
    rows = []
    for prompt in ["prompt_basic", "prompt_constrained"]:
        result = json.loads((SAVED_OUTPUTS / "qwen_vl" / prompt / "val_metrics.json").read_text())
        rows.append(dict(prompt=prompt, split="validation", accuracy=result["accuracy"], macro_f1=result["macro_f1"], invalid_rate=result["invalid_rate"]))
    result = json.loads((SAVED_OUTPUTS / "qwen_vl/test_metrics.json").read_text())
    rows.append(dict(prompt=result["prompt_key"], split="test", accuracy=result["accuracy"], macro_f1=result["macro_f1"], invalid_rate=result["invalid_rate"]))
    prompt_comparison = pd.DataFrame(rows)
    display(prompt_comparison.style.format({"accuracy": "{:.4f}", "macro_f1": "{:.4f}", "invalid_rate": "{:.4f}"}))
    '''), code('''
    answers = pd.read_csv(SAVED_OUTPUTS / "qwen_vl/test_predictions.csv", keep_default_na=False)
    parsed = answers.raw_output.map(parse_output)
    parser_valid = parsed.map(lambda item: item[1])
    print("Recomputed invalid answers:", int((~parser_valid).sum()), "/", len(answers))
    assert int((~parser_valid).sum()) == result["invalid_count"]
    display(answers[["true_name", "raw_output", "parsed_name", "valid", "correct"]].head(8))
    print("Examples rejected by the exact-label parser:")
    display(answers.loc[~parser_valid, ["true_name", "raw_output"]].head(6))
    '''), code('''
    validation = prompt_comparison.query("split == 'validation'").set_index("prompt")
    validation[["accuracy", "macro_f1", "invalid_rate"]].plot.bar(figsize=(9, 4), rot=10)
    plt.title("Prompt choice uses validation only"); plt.ylabel("fraction")
    plt.tight_layout(); plt.show()
    info = json.loads((SAVED_OUTPUTS / "qwen_vl/summary.json").read_text())["model_info"]
    pd.DataFrame([info]).T.rename(columns={0: "recorded_setting"})
    ''')]


def add_reproduction(cells, number):
    extra_heading(cells, number, "Check selected checkpoint files now", "These hashes are recomputed from the local files during this notebook run. The saved 20-image four-model report is shown separately.")
    cells += [code('''
    saved_repro = json.loads((SAVED_OUTPUTS / "reproducibility/summary.json").read_text())
    rows = []
    for name, info in saved_repro["checkpoints_staged"].items():
        path = CHECKPOINT_DIR / info["source"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        rows.append(dict(model=name, bytes=path.stat().st_size, sha256_matches=digest.hexdigest() == info["source_sha256"]))
    checkpoint_checks = pd.DataFrame(rows)
    display(checkpoint_checks)
    assert checkpoint_checks.sha256_matches.all()
    '''), md(f"## {number + 1}. Reload the custom CNN and reproduce its 20 predictions\n\nThis is new CPU inference with the selected custom checkpoint, the original normalization, flip averaging and prior correction. It does not load the three ImageNet backbones."), code('''
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    custom_info = saved_repro["members"]["custom_cnn"]
    checkpoint_path = CHECKPOINT_DIR / custom_info["checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    custom = FlowerCNN(four_blocks=True).cpu().eval()
    custom.load_state_dict(checkpoint["model"])
    subset = pd.read_csv(SAVED_OUTPUTS / "reproducibility/repro_subset.csv")
    norm = json.loads((INPUT_SPLIT_DIR / "custom_cnn_normalization.json").read_text())
    mean_rgb = torch.tensor(norm["mean_rgb"])[:, None, None]
    std_rgb = torch.tensor(norm["std_rgb"])[:, None, None]
    tensors = []
    with ZipFile(DATA_ZIP) as archive:
        for member in subset.zip_member:
            with Image.open(BytesIO(archive.read(member))) as image:
                rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy() / 255).permute(2, 0, 1)
            tensors.append((tensor - mean_rgb) / std_rgb)
    images = torch.stack(tensors)
    with torch.inference_mode():
        prob = torch.softmax(custom(images), 1)
        if custom_info["tta"]:
            prob = (prob + torch.softmax(custom(torch.flip(images, dims=[3])), 1)) / 2
    train = pd.read_csv(INPUT_SPLIT_DIR / "train_ids.csv")
    prior = train.class_id.value_counts().reindex(range(104), fill_value=0).to_numpy(dtype=float) / len(train)
    adjusted = np.log(np.clip(prob.numpy(), 1e-12, None)) - custom_info["tau"] * np.log(prior)[None, :]
    adjusted -= adjusted.max(1, keepdims=True)
    reproduced = np.exp(adjusted); reproduced /= reproduced.sum(1, keepdims=True)
    predicted_ids = reproduced.argmax(1)
    saved = pd.read_csv(SAVED_OUTPUTS / "evaluation/test_predictions_custom_cnn.csv").set_index("zip_member")
    expected = saved.loc[subset.zip_member]
    match = predicted_ids == expected.pred_id.to_numpy()
    check = pd.DataFrame({"image": subset.zip_member, "true": expected.true_name.to_numpy(),
                          "saved_prediction": expected.pred_name.to_numpy(), "new_pred_id": predicted_ids, "matches": match})
    display(check)
    print("Actual CPU prediction agreement:", int(match.sum()), "/", len(match))
    assert match.all()
    '''), md(f"## {number + 2}. Read the original four-model reproduction report\n\nThe table below is historical evidence. Only checkpoint hashes and the custom-CNN sample were recomputed in this local discussion run."), code('''
    rows = [dict(model=name, saved_matches=info["matches"], saved_subset=info["subset_size"],
                 saved_max_probability_difference=info["prob_max_abs_diff"])
            for name, info in saved_repro["members"].items()]
    display(pd.DataFrame(rows))
    print("Saved ensemble agreement:", saved_repro["ensemble"]["matches"], "/", saved_repro["ensemble"]["subset_size"])
    print("Scope: a fixed 20-image inference check, not full retraining.")
    ''')]


def generate(path):
    key = path.name.split("_")[0]
    original = json.loads(path.read_text())
    title, intro = INTROS[key]
    cells = [md(f"# {key} · {title}\n\n{intro}"), md("## 1. Setup: where are the data and saved results?\n\nUse the same files on Colab and in this local archive. New outputs go to `Notebook Runs` / `notebook_runs`, so the preserved original artifacts are read-only inputs."), code(COMMON)]
    if key not in {"00", "01"}:
        cells += [md("## 2. Settings\n\nThe CPU discussion pass inspects data, definitions and recorded results. Full training, generation and model recomputation are explicit switches."), code(FLAGS)]
    section = 2 if key in {"00", "01"} else 3
    index = 0
    source_sections = HEADINGS[key]
    for old in original["cells"]:
        if old["cell_type"] != "code":
            continue
        source = adapted("".join(old["source"]), key)
        if index == 0:
            cells.append(md(f"## {section}. Imports and experiment configuration\n\nKeep the original model choices, hyperparameters and validation selection rules. Edit the paths or run identifiers only when starting the corresponding experiment."))
            section += 1
            gate = None
        else:
            heading, why = source_sections[min(index-1, len(source_sections)-1)]
            cells.append(md(f"## {section}. {heading}\n\n{why}"))
            section += 1
            gate = None
            if key in {"02", "03"} and index >= 3:
                gate = "RUN_TRAINING"
            if key == "02b" and index >= 4:
                gate = "RUN_TRAINING"
            if key == "04" and index >= 2:
                gate = "RUN_MODEL_INFERENCE"
            if key == "05" and index not in {1, 3}:
                gate = "RUN_GENERATION"
            if key == "06" and index >= 2:
                gate = "RUN_REPRODUCTION"
        cells.extend(blocks(source, gate))
        index += 1
    extras(cells, key, section)
    cells.append(md("### How to read the saved outputs\n\nExecution counts and displayed tables/figures come from the local CPU discussion pass recorded in `docs/notebook-execution.json`. Tables labeled as saved runs read the historical artifacts. A disabled GPU driver does not represent a new training or generation run."))
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "flower_project": {"style_reference": "https://github.com/ezzeldinmm/AI-text-detection/tree/main/Notebooks", "preserved_source": "archive/notebooks-before-style/" + path.name}}, "cells": cells}
    (TARGET / path.name).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    return {"file": path.name, "cells": len(cells), "code_cells": sum(c["cell_type"] == "code" for c in cells)}


def main():
    summary = [generate(path) for path in sorted(SOURCE.glob("*.ipynb"))]
    (ROOT / "docs/notebook-style.json").write_text(json.dumps({"reference_repository": "https://github.com/ezzeldinmm/AI-text-detection", "style": ["numbered descriptive headings", "short explanatory paragraphs before code", "separate setup and settings", "helpers split at function boundaries", "Pandas tables and visible plots", "explicit runtime and saved-result scope"], "notebooks": summary}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
