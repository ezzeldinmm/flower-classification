"""Build the repository view and documentation from preserved source artifacts.

Uses only the Python standard library. Does not train or modify source snapshots.
"""
from pathlib import Path
import csv
import html
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DRIVE = ROOT / "archive" / "drive"
WORK = DRIVE / "Working Outputs" if (DRIVE / "Working Outputs").exists() else ROOT / "results"
DATA_SOURCE = WORK if (DRIVE / "Working Outputs").exists() else ROOT / "data"
RUN_SOURCE = WORK / "runs" if (DRIVE / "Working Outputs").exists() else ROOT / "runs"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n")


def table(headers, values):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in values],
    ])


def pct(value):
    return f"{100 * float(value):.2f}%"


def svg(name, title, subtitle, body, height=650):
    text = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}">
<rect width="1200" height="{height}" fill="#f7fafc"/>
<style>text{{font-family:Arial,Helvetica,sans-serif;fill:#172b42}}.title{{font-size:32px;font-weight:700}}.sub{{font-size:17px;fill:#53677c}}.label{{font-size:20px}}.small{{font-size:16px}}.strong{{font-weight:700}}</style>
<text x="44" y="54" class="title">{html.escape(title)}</text>
<text x="44" y="87" class="sub">{html.escape(subtitle)}</text>
{body}
</svg>'''
    write(ROOT / "report_figures" / "diagrams" / (name + ".svg"), text)


def box(x, y, w, h, title, detail="", fill="#e3f1f2"):
    result = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="#a7bcc8"/>'
    result += f'<text x="{x+w/2}" y="{y+30}" text-anchor="middle" class="label strong">{html.escape(title)}</text>'
    if detail:
        result += f'<text x="{x+w/2}" y="{y+57}" text-anchor="middle" class="small">{html.escape(detail)}</text>'
    return result


def arrow(x1, y1, x2, y2):
    return f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#53677c" stroke-width="3" fill="none"/><circle cx="{x2}" cy="{y2}" r="4" fill="#53677c"/>'


def organize():
    # Preserve all raw files in archive; publish small evidence in a readable layout.
    for path in WORK.rglob("*"):
        if not path.is_file() or path.suffix in {".pt", ".part"}:
            continue
        relative = path.relative_to(WORK)
        if relative.parts[0] in {"splits", "data_profile"}:
            target = ROOT / "data" / relative
        elif relative.parts[0] == "runs":
            target = ROOT / relative
        else:
            target = ROOT / "results" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != target.resolve():
            shutil.copy2(path, target)
    source_figures = ROOT / "archive" / "local-project" / "report" / "assets"
    for path in source_figures.iterdir() if source_figures.exists() else []:
        if path.suffix.lower() in {".png", ".jpg"}:
            target = ROOT / "report_figures" / "figures" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def cleaning_examples():
    """Extract original PNG bytes for two real duplicate groups; never edit pixels."""
    provenance = ROOT / "docs" / "cleaning-examples.json"
    archive = DRIVE / "Copy of DL_Final_Project.zip"
    if not archive.exists():
        return read_json(provenance) if provenance.exists() else []
    mapping = read_json(DATA_SOURCE / "splits" / "class_to_idx.json")
    inverse = {int(value): name for name, value in mapping.items()}
    groups = {}
    for row in rows(DATA_SOURCE / "data_profile" / "duplicate_training_images.csv"):
        groups.setdefault(row["rgb_sha256"], []).append(row)
    train = {r["zip_member"] for r in rows(DATA_SOURCE / "splits" / "train_ids.csv")}
    val = {r["zip_member"] for r in rows(DATA_SOURCE / "splits" / "val_ids.csv")}
    result = []
    with zipfile.ZipFile(archive) as source:
        for index, (fingerprint, group) in enumerate(list(groups.items())[:2], 1):
            assert len(group) == 2
            members = [r["zip_member"] for r in group]
            split = "Training" if all(m in train for m in members) else "Validation"
            assert all(m in train for m in members) or all(m in val for m in members)
            images = []
            for side, member in zip(["a", "b"], members):
                target = ROOT / "report_figures" / "examples" / f"duplicate-{index}-{side}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(member))
                images.append(target.relative_to(ROOT).as_posix())
            result.append({"class_id": int(group[0]["class_id"]), "class_name": inverse[int(group[0]["class_id"])], "rgb_sha256": fingerprint, "source_members": members, "images": images, "assigned_split": split, "source_file_sha256": [hashlib.sha256((ROOT / image).read_bytes()).hexdigest() for image in images], "fingerprint_scheme": "SHA256(dimensions + RGB format prefix + decoded RGB bytes)"})
    write(provenance, json.dumps(result, indent=2))
    return result


def experiments():
    result = []
    for path in sorted(RUN_SOURCE.rglob("epochs.csv")):
        if path.parent.name == "smoke":
            continue
        history = rows(path)
        config = read_json(path.parent / "config.json")
        best = max(history, key=lambda r: (float(r["val_macro_f1"]), -float(r["val_loss"]), -int(r["epoch"])))
        rel = path.parent.relative_to(RUN_SOURCE)
        result.append(dict(
            model=config.get("model", config.get("model_version", "custom_cnn")),
            run=path.parent.name,
            path=str(rel),
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"],
            augment=config.get("augment", True),
            logged_epochs=len(history),
            best_epoch=int(best["epoch"]),
            val_accuracy=float(best["val_accuracy"]),
            val_macro_f1=float(best["val_macro_f1"]),
            train_seconds_logged=sum(float(r["train_seconds"]) for r in history),
        ))
    path = ROOT / "results" / "experiment_summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    return result


def diagrams(test, exps, qwen):
    body = ""
    for i, (title, detail) in enumerate([
        ("12,753 images", "Training partition audited"),
        ("0 unreadable", "No corrupt images removed"),
        ("11 duplicate pairs", "22 images retained in groups"),
        ("104 classes", "All represented in both splits"),
    ]):
        body += box(40+i*290, 135, 265, 85, title, detail)
    stages = [("Inspect", "Decode RGB; check labels"), ("Fingerprint", "Hash decoded pixel bytes"), ("Group", "Keep identical images together"), ("Split", "10,202 train / 2,551 val")]
    for i,(title,detail) in enumerate(stages):
        x=40+i*290
        body += box(x, 300, 265, 85, title, detail)
        if i < 3:
            body += arrow(x+265,342,x+290,342)
    body += '<text x="45" y="445" class="label">Each duplicate pair stays entirely in training or entirely in validation.</text>'
    body += '<text x="45" y="485" class="label">No image IDs or exact RGB hashes cross the saved train/validation boundary.</text>'
    svg("data-cleaning", "Cleaning means checking quality and preventing leakage", "These are the actual training audit results. Duplicate images were grouped, not deleted.",body,530)

    body = box(45, 140, 300, 90, "Dataset audit", "12,753 training / 3,712 test")
    body += arrow(345, 185, 415, 185) + box(415, 140, 340, 90, "Duplicate-aware split", "10,202 train / 2,551 validation")
    body += arrow(755, 185, 825, 185) + box(825, 140, 330, 90, "Prepare images", "Train-only stats and augmentation")
    body += arrow(990, 230, 585, 305) + box(350, 305, 470, 90, "Train and compare CNNs", "Scratch CNN + three ImageNet backbones")
    body += arrow(585, 395, 585, 465) + box(350, 465, 470, 90, "Select on validation", "Checkpoints, post-processing, fusion, prompts")
    body += arrow(820, 510, 870, 510) + box(870, 465, 285, 90, "Final test", "104 classes; six systems")
    body += box(45, 305, 255, 90, "Zero-shot Qwen-VL", "Basic vs constrained prompt", "#fff0d9")
    body += arrow(170, 395, 350, 510)
    svg("pipeline", "One dataset, one selection protocol", "The held-out test set measures the final choices; it does not choose them.", body, 610)

    body = ""
    stages = [("Input", "3 x 224 x 224"), ("Conv block 1", "32 x 112 x 112"), ("Conv block 2", "64 x 56 x 56"), ("Conv block 3", "128 x 28 x 28"), ("Conv block 4", "256 x 28 x 28")]
    for i, (title, detail) in enumerate(stages):
        x = 35 + 235 * i
        body += box(x, 140, 215, 90, title, detail)
        if i < 4:
            body += arrow(x+215, 185, x+235, 185)
    body += '<text x="45" y="279" class="label">Blocks 1-3: 3x3 Conv + BatchNorm + ReLU + 2x2 MaxPool</text>'
    body += '<text x="45" y="315" class="label">Block 4: 3x3 Conv + BatchNorm + ReLU; no extra MaxPool</text>'
    body += box(50, 365, 280, 90, "Global average pool", "256 values") + arrow(330,410,400,410)
    body += box(400,365,280,90,"Dropout 0.25","Training mode only") + arrow(680,410,750,410)
    body += box(750,365,390,90,"Linear 256 to 104","One raw logit per flower class")
    body += '<text x="45" y="510" class="label strong">415,624 parameters | random initialization | selected checkpoint: epoch 24</text>'
    svg("custom-cnn", "Custom CNN: the selected four-block architecture", "The earlier three-block baseline has 106,888 parameters. Depth and tuning experiments are distinguished.", body, 550)

    body = ""
    labels = {"custom_cnn":"Custom CNN", "vgg16":"VGG-16", "resnet18":"ResNet-18", "googlenet":"GoogLeNet", "ensemble":"Ensemble"}
    values = [(labels[r["model"]], float(r["test_accuracy"]), float(r["test_macro_f1"])) for r in test]
    values.append(("Qwen-VL", qwen["accuracy"], qwen["macro_f1"]))
    for i,(name,acc,f1) in enumerate(values):
        y=150+i*73
        body += f'<text x="45" y="{y+15}" class="label strong">{name}</text>'
        for v,offset,color in [(acc,0,"#087f8c"),(f1,23,"#f0a44c")]:
            body += f'<rect x="235" y="{y-3+offset}" width="{v*820:.1f}" height="18" rx="4" fill="{color}"/>'
            body += f'<text x="{245+v*820:.1f}" y="{y+12+offset}" class="small">{100*v:.2f}%</text>'
    body += '<text x="235" y="625" class="small">Teal: accuracy | Amber: macro-F1 | Same 3,712-image test set</text>'
    svg("test-comparison", "Final test results", "Weighted probability fusion is the validation-selected ensemble; Qwen is zero-shot.", body, 660)

    body=""
    weights = read_json(WORK / "evaluation" / "ensemble_selected.json")["member_val_macro_f1_weights"]
    for i,(name,weight) in enumerate(weights.items()):
        y=135+i*95
        body+=box(45,y,315,75,labels[name],f"validation macro-F1 = {weight:.4f}")
        body+=arrow(360,y+38,495,310)
    body+=box(495,260,315,100,"Weighted probability mean","Normalize weights, then combine")
    body+=arrow(810,310,865,310)+box(865,260,290,100,"104 probabilities","argmax gives the class")
    body+='<text x="45" y="575" class="label">88.55% accuracy vs 87.02% for ResNet-18; inference cost rises from 6.3 to 28.9 ms/image.</text>'
    svg("ensemble", "Ensemble: combine predictions, not network weights", "Complementary predictions can help; a weaker member is not proven useful without an ablation.", body, 615)

    body=""
    configs=[("Custom (3-block)","three_block_cnn_v1",["no_augmentation","augmentation","lower_lr","higher_weight_decay"]),
             ("VGG-16","vgg16",["frozen","finetune","lower_lr","higher_weight_decay"]),
             ("ResNet-18","resnet18",["frozen","finetune","lower_lr","higher_weight_decay"]),
             ("GoogLeNet","googlenet",["frozen","finetune","lower_lr","higher_weight_decay"])]
    colors=["#087f8c","#47a9ac","#f0a44c","#b16d41"]
    for i,(title,model,runs) in enumerate(configs):
        x=45+(i%2)*590;y=145+(i//2)*255
        body+=f'<text x="{x}" y="{y}" class="label strong">{title}</text>'
        for j,run in enumerate(runs):
            r=next(e for e in exps if e["model"]==model and e["run"]==run)
            yy=y+35+j*45
            body+=f'<text x="{x}" y="{yy+13}" class="small">{run}</text>'
            body+=f'<rect x="{x+180}" y="{yy}" width="{r["val_macro_f1"]*290:.1f}" height="20" rx="3" fill="{colors[j]}"/>'
            body+=f'<text x="{x+190+r["val_macro_f1"]*290:.1f}" y="{yy+15}" class="small">{100*r["val_macro_f1"]:.2f}%</text>'
    body+='<text x="45" y="665" class="small">Best validation macro-F1 from epoch logs. Frozen: 3 epochs; fine-tune variants: 5; custom: 8.</text>'
    svg("validation-experiments","What the experiment logs show","These are validation comparisons, not additional test-selected headline models.",body,700)


def main():
    organize()
    examples = cleaning_examples()
    exps = experiments()
    test = rows(WORK / "evaluation" / "test_metrics.csv")
    qwen = read_json(WORK / "qwen_vl" / "test_metrics.json")
    diagrams(test, exps, qwen)
    metrics = table(["System", "Test accuracy", "Test macro-F1", "ms / image", "Parameters"], [
        [r["display_name"], pct(r["test_accuracy"]), pct(r["test_macro_f1"]), f'{float(r["ms_per_image"]):.1f}', f'{int(r["parameters"]):,}'] for r in test
    ] + [["Qwen2.5-VL-3B (zero-shot)",pct(qwen["accuracy"]),pct(qwen["macro_f1"]),f'{qwen["ms_per_image"]:.1f}',"3B checkpoint"]])
    compact = []
    for model in ["three_block_cnn_v1","vgg16","resnet18","googlenet"]:
        for e in exps:
            if e["model"] != model or e["run"] in {"baseline_continuation"}:
                continue
            compact.append(["Custom 3-block" if model=="three_block_cnn_v1" else model,e["run"],pct(e["val_accuracy"]),pct(e["val_macro_f1"]),e["best_epoch"],f'{e["train_seconds_logged"]:.1f}'])
    experiments_md = table(["Model","Experiment","Val accuracy","Val macro-F1","Best epoch","Logged train seconds"],compact)
    fusion = rows(WORK / "evaluation" / "ensemble_metrics.csv")
    fusion_md=table(["Fusion rule","Val macro-F1","Test accuracy","Test macro-F1","Selected"],[[r["scheme"],pct(r["val_macro_f1"]),pct(r["test_accuracy"]),pct(r["test_macro_f1"]),r["selected"]] for r in fusion])
    prompts=[]
    for key in ["prompt_basic","prompt_constrained"]:
        r=read_json(WORK / "qwen_vl" / key / "val_metrics.json")
        prompts.append([key,"Validation",pct(r["accuracy"]),pct(r["macro_f1"]),pct(r["invalid_rate"])])
    prompts.append(["prompt_constrained","Test",pct(qwen["accuracy"]),pct(qwen["macro_f1"]),pct(qwen["invalid_rate"])])
    prompts_md=table(["Prompt","Split","Accuracy","Macro-F1","Invalid rate"],prompts)
    duplicates_md=table(["Flower class","Image A","Image B","Saved split"],[
        [r["class_name"],f'![Duplicate image A]({r["images"][0]})',f'![Duplicate image B]({r["images"][1]})',r["assigned_split"]] for r in examples
    ])
    README = f'''<div align="center">

# 🌸 Which flower is this?
### Classifying 104 flower types with a custom CNN, VGG-16, ResNet-18, GoogLeNet and Qwen-VL

![Python](https://img.shields.io/badge/Python-3.9_CPU_tested-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8_CPU_tested-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-104_flower_classes-6f42c1)
![Best accuracy](https://img.shields.io/badge/Selected_test_accuracy-88.55%25-2ea44f)

**Deep Learning course · Final Project · Task 1**

[Objective](#-objective) · [Dataset](#-dataset) · [Preparation](#-data-preparation) ·
[Architectures](#-model-architectures) · [Training](#-training--fine-tuning-strategy) ·
[Results](#-results) · [Ensemble](#-ensemble-learning) · [Qwen-VL](#-qwen-vl-zero-shot-prompting) ·
[Error analysis](#-error-analysis) · [Conclusion](#-conclusion) · [Run it](#-run-it-yourself)

</div>

---

## 📖 Start here

- [Run the notebooks in Google Colab](docs/COLAB.md)
- [Technical report](report/report.pdf) and [assignment requirements](report/project-requirements.pdf)
- [Complete experiment summary](results/experiment_summary.csv), [CNN test metrics](results/evaluation/test_metrics.csv), and [Qwen test metrics](results/qwen_vl/test_metrics.json)
- [Source and download inventory](docs/ARTIFACTS.md), [verification script](scripts/verify_package.py), and [GitHub preparation](docs/GITHUB.md)
- [Original Drive project](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw)

The eight notebooks include **real saved CPU outputs** for discussion: data auditing, preprocessing, DataFrames, architecture inspection, result comparisons, and a 20-image custom-CNN inference check. Full training and Qwen generation remain optional GPU stages. Historical experiment tables are labeled separately. See the [notebook guide](docs/NOTEBOOKS.md) and [execution record](docs/notebook-execution.json).

---

## 🎯 Objective

Given a flower image, predict **one of 104 flower classes**. Compare learning from scratch, ImageNet transfer learning, zero-shot vision-language prompting, and an ensemble under the same held-out test protocol.

| Approach | Systems | What learns from the flower training split? |
| --- | --- | --- |
| From scratch | Custom CNN, three/four-block experiments | All convolutional layers and the classification head |
| Transfer learning | VGG-16 · ResNet-18 · GoogLeNet | New head, then the last feature stage |
| Zero-shot | Qwen2.5-VL-3B-Instruct | No model weights; compare prompts on validation |
| Ensemble | Weighted probabilities from the four CNNs | No new network; choose the fusion rule on validation |

Every CNN returns 104 logits; `softmax` converts them to probabilities and `argmax` selects a class. Choose checkpoints, prompts, post-processing and fusion on **validation**. Use the official test set for final reporting.

The full write-up is in the [technical report](report/report.pdf); the [assignment PDF](report/project-requirements.pdf) is included for comparison.

![Pipeline](report_figures/diagrams/pipeline.png)

---

## 📚 Dataset

The Petals to the Metal dataset contains **16,465 images** across 104 classes. The supplied training partition contains 12,753 images; it is split into **10,202 training / 2,551 validation**. The separate **3,712-image test set** is reserved for final evaluation.

| Partition | Images | Purpose |
| --- | --- | --- |
| Training | 10,202 | Fit model weights and custom normalization |
| Validation | 2,551 | Select experiments, checkpoints, prompts and fusion |
| Official test | 3,712 | Report final performance |
| **Total** | **16,465** | **104 classes** |

### What the raw training data looks like

![Examples from several training classes](report_figures/figures/training_examples.jpg)

Each folder identifies a numeric class, which is mapped to a flower name. The loader reads images from the ZIP on demand and returns the image tensor with that class ID.

---

## 🧹 Data preparation

### Cleaning: what was checked and what changed

![Cleaning and duplicate-aware split](report_figures/diagrams/data-cleaning.png)

1. **Check the archive and labels.** Verify the expected class list, folder structure, and unique image paths. Check that every image can be decoded.
2. **Inspect training image properties.** The audit found RGB images at 192 x 192 and no unreadable training images. There was no corrupt-image removal step to perform.
3. **Find exact duplicates.** Hash the dimensions, RGB format prefix, and decoded pixel bytes, rather than treating different filenames as different visual content. The audit found 11 duplicate pairs with no conflicting labels.
4. **Keep duplicate groups together.** Both members go to training or both go to validation. We retain the images and prevent identical content from leaking across the split.
5. **Save and check the split.** Use stratification and seed 42, then verify no overlapping paths or exact RGB hashes. Save the IDs and class mapping for every model.

These are two actual duplicate groups extracted unchanged from the training archive. Each pair has the same decoded-pixel fingerprint and remains in one saved split:

{duplicates_md}

[Image source paths and fingerprints](docs/cleaning-examples.json) record where these examples came from.

### Preprocessing: turn an image into a model input

- Audit: all 12,753 training images were readable, RGB, and 192 x 192. No unreadable training images or conflicting-label exact duplicate groups were found.
- Duplicate policy: 11 exact duplicate pairs were retained, with each group assigned wholly to training or validation. This prevents identical content crossing that boundary; duplicates were not deleted.
- Split: stratified where feasible, seed 42, saved image IDs, and consistent class-to-index mapping.
- Custom CNN: bilinear resize to 224 x 224, scale by 1/255, then normalize using training-only RGB statistics. Mean: `[0.44866, 0.41553, 0.30197]`; std: `[0.27955, 0.24194, 0.26951]`.
- Custom augmentation experiments: random square crop with side 85-100% of the shorter side and horizontal flip. Transfer-learning training uses 90-100% crop and flip. Random augmentation affects training only.
- Pretrained models use architecture-appropriate ImageNet preprocessing. Validation/test transforms are deterministic, except explicitly selected multi-view inference described below.

![Training class distribution](report_figures/figures/training_class_distribution.png)

![Preprocessing example](report_figures/figures/preprocessing_example.jpg)

The figure shows an original training image, its resized view, and an augmented training view. Resizing makes batches consistent; cropping and mirroring provide different training views of the same class. Pixel scaling and normalization are numerical operations, so their effect is explained below rather than shown as a normal-color photograph:

```python
image = image.convert("RGB")
image = image.resize((224, 224), Image.Resampling.BILINEAR)
pixels = np.array(image, dtype=np.float32) / 255.0
tensor = torch.from_numpy(pixels).permute(2, 0, 1)
tensor = (tensor - mean) / std
```

`permute` changes height/width/channels into channels/height/width, the format expected by PyTorch. `mean` and `std` come only from the training split. Validation and test do not receive random training augmentation. The selected custom model uses no training augmentation; its separate inference-time flip averaging is described in the results section.

Class counts are unequal. Macro-F1 gives every class equal importance, while accuracy counts every image equally. [Audit evidence](data/data_profile/dataset_profile.json) and [saved splits](data/splits/) provide the details.

---

## 🧠 Model architectures

### Custom CNN

![Custom CNN architecture](report_figures/diagrams/custom-cnn.png)

The model starts with random weights. The first three stages use 3 x 3 convolution, BatchNorm, ReLU, and 2 x 2 max pooling. The optional fourth stage adds 256-channel convolution, BatchNorm, and ReLU **without another pooling layer**. Global average pooling summarizes each channel; dropout (`p=0.25`) regularizes the head, followed by 104 raw logits.

The three-block baseline has **106,888 parameters**; the selected four-block network has **415,624**. Training uses AdamW and multiclass cross-entropy. Cross-entropy consumes raw logits; softmax is used when probabilities are needed. Dropout runs only during training. The selected four-block training run used **no training augmentation**.

### ImageNet transfer learning

| Model | Main architectural idea | Frozen stage | Fine-tuned feature layers | Selected test checkpoint |
| --- | --- | --- | --- | --- |
| VGG-16 | Sequential stacks of small convolutions | New `classifier.6` only | `features.24`, `.26`, `.28` plus head | `finetune/epoch_005.pt` |
| ResNet-18 | Residual connections support gradient flow | New `fc` only | `layer4` plus head | `higher_weight_decay/epoch_003.pt` |
| GoogLeNet | Inception branches capture multiple scales | New `fc` only | `inception5a`, `inception5b` plus head | `higher_weight_decay/epoch_005.pt` |

Each head is changed to 104 classes. Early pretrained features are retained while later layers adapt to flowers. Frozen BatchNorm statistics remain fixed. The optimizer receives only trainable parameters. Transfer-learning checkpoints store layer deltas, so loading requires the matching ImageNet backbone and the notebook's `load_delta` function.

---

## 🏋️ Training & fine-tuning strategy

**Common to the CNNs:** AdamW · multiclass cross-entropy on logits · seed 42 · batch size 32 · checkpoint every epoch · select using validation macro-F1.

| Setting | Custom CNN | Pretrained CNNs |
| --- | --- | --- |
| Seed / batch size | 42 / 32 | 42 / 32 |
| Learning rates | 0.001, 0.0003 | Frozen 0.001; fine-tuning 0.0001, 0.00003 |
| Weight decay | 0.0001, 0.001 | 0.0001, 0.001 |
| Original schedules | Four baseline experiments, 8 epochs each | Frozen 3 epochs; each fine-tuning variant 5 epochs |
| Additional custom development | Three-block continuation to 16; four-block run to 16, then continuation to 24 | Not applicable |
| Selection | Validation macro-F1; training ties use lower validation loss, then earlier epoch | Same training ranking |

Learning rate controls update size. A smaller rate protects useful pretrained features during fine-tuning. Weight decay discourages large weights. These are limited experiments, not proof that the settings are globally optimal; dropout and batch size were not independently swept.

![Validation experiment comparison](report_figures/diagrams/validation-experiments.png)

<details>
<summary>All baseline and transfer-learning experiments</summary>

{experiments_md}

</details>

Values above come from each experiment's **best logged validation epoch**. Logged training seconds exclude validation and do not add the preceding frozen stage to a fine-tuning run. Continuation logs cover only their additional epochs; the full [experiment CSV](results/experiment_summary.csv) preserves those distinctions.

The custom hyperparameter sweep concerns the **three-block baseline**. The four-block model was a separate depth/continuation experiment, not an independent full sweep. At a matched 16-epoch cap, validation macro-F1 was 27.66% for three blocks versus 40.72% for four. Continuing four blocks to epoch 24 reached 45.80% before post-processing. [Depth comparison](runs/custom_cnn/four_block_no_augmentation/depth_comparison.json).

The optional `02b_Custom_CNN_v2.ipynb` source is included. It was not an evaluated candidate in the saved final selection and has no completed run artifacts in this snapshot.

<details>
<summary>Training curves</summary>

![Original custom CNN training and validation curves](runs/custom_cnn/learning_curves.png)

![Selected model validation development](report_figures/figures/fig_curves.png)

The custom curve panel covers continuation epochs 17-24; the original logs remain available under `runs/`.

</details>

---

## 📊 Results

Official test set: **3,712 images** · **104 classes** · all headline settings fixed on validation.

{metrics}

![Final test comparison](report_figures/diagrams/test-comparison.png)

### Key comparisons

- **Best selected system:** the weighted CNN ensemble — **88.55% accuracy**, **87.35% macro-F1**.
- **Best single model:** ResNet-18 — **87.02% accuracy**, **85.39% macro-F1**. The ensemble gains **1.54 percentage points** of accuracy and uses all four CNNs at inference.
- **Transfer learning vs scratch:** all three pretrained CNNs outperform the selected custom CNN (55.25% accuracy). Their ImageNet features are useful starting points for this limited flower dataset.
- **Custom depth:** at the same 16-epoch cap, four blocks reach **40.72% validation macro-F1**, versus **27.66%** for three. The selected four-block run continues to epoch 24.
- **Zero-shot vs trained CNNs:** Qwen reaches **48.63% test accuracy**. Listing the allowed labels improves its validation result and sharply reduces invalid answers.

Accuracy gives each image equal weight. Macro-F1 averages class F1 scores equally, making weak performance on small classes visible.

CNN timings include decoding, preprocessing, forward inference, and softmax in one T4 run. Qwen used a separate T4 generation run. Treat them as measurements of these runs, not a controlled universal hardware benchmark. The ensemble parameter total sums members; it is not a new trained backbone.

The custom result includes validation-selected horizontal-flip TTA and class-prior correction (`tau=0.45`). TTA averages original/mirrored probabilities; prior correction adjusts `log(p) - tau * log(training_class_prior)`, followed by normalization. Plain custom validation macro-F1 was 45.80%; selected post-processing reached 47.38%. Transfer-learning models were evaluated plain.

---

## 🧩 Ensemble learning

![Ensemble probability fusion](report_figures/diagrams/ensemble.png)

The ensemble combines **probabilities**, not network weights. Member weights are their validation macro-F1 scores, normalized to sum to one:

```python
w = np.asarray(weights, dtype=np.float64)
combined = np.tensordot(w / w.sum(), stacked_probabilities, axes=1)
predicted_class = combined.argmax(axis=1)
```

{fusion_md}

Weighted fusion won on validation and remained the headline test choice. Log-probability fusion has a higher test score, but replacing the choice after seeing test results would use test data for selection. The weak custom member may provide different predictions; no leave-one-member-out ablation proves its individual contribution.

---

## 💬 Qwen-VL: zero-shot prompting

Checkpoint: **`Qwen/Qwen2.5-VL-3B-Instruct`**. No flower-specific fine-tuning or adapter training was performed. A basic prompt asks for the flower name; the constrained prompt supplies all 104 allowed names and requests exactly one label.

{prompts_md}

The parser lowercases, collapses whitespace, and strips edge punctuation/quotes. Anything not exactly matching an allowed cleaned class name counts as **incorrect**, including invalid answers. The constrained prompt was selected on validation before the test run.

Recorded setup: Tesla T4, 4-bit NF4, float16 compute, batch 8, greedy decoding, maximum 16 new tokens, about 2.75 GB peak allocated GPU memory. Generation cost was about 276 ms/image on test. [Prompt selection](results/qwen_vl/selected_prompt.json).

---

## 🔍 Error analysis

![Ensemble confusion matrix](report_figures/figures/confusion_ensemble.png)

![Misclassified ensemble examples](report_figures/figures/misclassified_ensemble.jpg)

<details>
<summary>Correctly classified examples</summary>

![Correct ensemble examples](report_figures/figures/correct_ensemble.jpg)

</details>

The ensemble correctly classified 3,287 of 3,712 test images. Its most frequent ordered confusion was **windflower to wild geranium (8 images)**. Similar petals, color, background, and rare-class support are plausible failure factors, not experimentally isolated causes. Per-class metrics and confusion tables are in [evaluation results](results/evaluation/).

### Reproducibility

A saved fresh-runtime check reloaded four selected checkpoints, verified hashes, and matched every CNN and the ensemble on **20 fixed images (20/20)**. This checks inference reproduction on a sample; it does not reproduce full training or validate every test probability. [Saved summary](results/reproducibility/summary.json).

The new local CPU pass also recomputes checkpoint hashes and reloads the selected custom CNN: its predictions match **20/20** on the fixed sample. Saved-probability ensemble fusion matches **3,712/3,712** saved decisions. These checks are distinct from the historical four-model report. See the [execution record](docs/notebook-execution.json).

---

## ✅ Conclusion

- 🏆 **Best selected result:** weighted ensemble, 88.55% accuracy and 87.35% macro-F1.
- ⚡ **Strong single-model choice:** ResNet-18, 87.02% accuracy at a recorded 6.3 ms/image.
- 🧠 **Pretrained visual features** outperform learning from scratch in these experiments. Custom depth and longer training improve the scratch baseline.
- 🧩 **Fusion trades compute for accuracy.** Validation chooses the reported rule; a higher test score does not justify changing it afterward.
- 🚧 **Limits:** one training seed, a small parameter sweep, unequal class support, partial backbone fine-tuning, strict Qwen parsing, and no ensemble-member ablation. Similar petals and backgrounds remain difficult. These results measure this flower dataset, not unrestricted real-world identification.

---

## 🚀 Run it yourself

### Repository layout

```text
flower-classification/
  README.md
  Notebooks/                 Eight notebooks with saved CPU outputs
  data/                      Saved splits, class mapping, image audit
  runs/                      Training configurations and epoch logs
  results/                   Evaluation, Qwen answers, reproduction evidence
  report_figures/            figures/, diagrams/, examples/
  report/                    Original PDF/HTML report and assignment PDF
  checkpoints/               External model files; README tracked, binaries ignored
  docs/                      Colab setup, notebook guide, provenance inventories
  scripts/                   Execution, documentation, verification tools
  archive/                   Complete local sources; excluded from Git
    local-project/           Original local Project snapshot
    drive/                   Complete original Drive hierarchy
      Copy of DL_Final_Project.zip
      Working Outputs/       Includes all epoch checkpoints
      Submission/            Original submission and shortcut
```

`archive/` keeps all files locally; it is excluded from Git along with checkpoint/data binaries. The tracked inventory records Drive IDs, original paths, local destinations, checksums, and shortcut relationships. The old `runs/custom_cnn/selected_checkpoint.json` is historical and points to an early three-block run. **Final evaluation selection is recorded by `evaluation/selected_custom_cnn.json`**, which points to four-block epoch 24. Original artifacts are preserved unchanged.

### Setup

For Colab, follow [the path and dependency guide](docs/COLAB.md). Locally, use a compatible Python / PyTorch / torchvision environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements-cnn.txt
pip install nbformat nbclient ipykernel
```

The recorded CPU execution used Python 3.9.6, torch 2.8.0 and torchvision 0.23.0. Qwen GPU dependencies are listed separately in `requirements-qwen.txt`; the [setup guide](docs/COLAB.md) records its historical environment.

### Reproduce and discuss

| Step | Notebook | CPU discussion outputs | Full compute stage |
| --- | --- | --- | --- |
| 00 | [Inspect data](Notebooks/00_Inspect_Drive_Dataset.ipynb) | Audit, DataFrame types, duplicate images | Full audit runs on CPU |
| 01 | [Prepare data](Notebooks/01_Prepare_Data.ipynb) | Split checks, training statistics, preprocessing images | Preparation runs on CPU |
| 02 | [Custom CNN](Notebooks/02_Custom_CNN.ipynb) | Model layers, parameter counts, saved experiment comparisons | `RUN_TRAINING=True` |
| Optional | [Custom CNN v2](Notebooks/02b_Custom_CNN_v2.ipynb) | Candidate inspection; no completed v2 result | `RUN_TRAINING=True` |
| 03 | [Transfer learning](Notebooks/03_Transfer_Learning.ipynb) | Trainable layers, saved frozen/fine-tuned comparisons | `RUN_TRAINING=True`, configure stage |
| 04 | [Evaluate](Notebooks/04_Evaluate.ipynb) | Scores, plots, confusions, mistakes, fusion checks | `RUN_MODEL_INFERENCE=True` |
| 05 | [Qwen-VL](Notebooks/05_QwenVL.ipynb) | Prompt comparison, actual answers, strict-parser checks | `RUN_GENERATION=True` |
| 06 | [Reproduce](Notebooks/06_Reproducibility_Check.ipynb) | Hashes and actual custom-CNN 20-image inference | `RUN_REPRODUCTION=True` |

**GitHub displays the saved cells and outputs.** Run cells in Colab or Jupyter. The saved CPU pass includes no new training, full pretrained-backbone inference or Qwen generation; historical training tables are labeled. See [why/how/what for each notebook](docs/NOTEBOOKS.md).

```bash
python scripts/execute_notebooks.py                # CPU path; needs external local artifacts
python scripts/verify_package.py --skip-archive   # Verify tracked evidence and outputs
```

### Data and checkpoints

The dataset ZIP and epoch checkpoints stay in the [original Drive folder](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw) and the complete local `archive/drive/` copy. They are excluded from Git. Restore the folder layout in [Colab setup](docs/COLAB.md) before execution. Saved CSVs, JSONs, plots and notebook outputs remain viewable without downloading the models.

Pretrained checkpoints contain layer deltas: restore the matching ImageNet base weights before applying them. A continuation run also needs its starting checkpoint in the configured new-output directory. The [artifact inventory](docs/ARTIFACTS.md) records preserved files and checksums.

---

## 👥 Authors and provenance

The original report credits Ezz ElDin Muhammed, Omar Mohamed, Marwan Osama, and Wassim Amr. Existing names and student IDs remain in the preserved report. Its fifth-member field is blank; this package does not invent a contributor. No project license has been selected; dataset and pretrained model terms remain separate.

All displayed numbers derive from saved project artifacts. The source report and requirements are retained for provenance; documentation notes historical limitations rather than claiming every original submission condition is satisfied.
'''
    write(ROOT / "README.md", README)
    print(f"Built README, {len(exps)} experiment summaries, 6 editable diagrams, and duplicate examples.")


if __name__ == "__main__":
    main()
