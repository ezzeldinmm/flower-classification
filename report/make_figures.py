"""Generate report figures from the saved evaluation artifacts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).parent / "assets"

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})

COLORS = {
    "custom_cnn": "#9c6ade",
    "vgg16": "#e8833a",
    "resnet18": "#2f7ed8",
    "googlenet": "#2aa876",
    "ensemble": "#c0392b",
    "qwen": "#7d3c98",
}


def read_csv(name):
    with open(ASSETS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- training curves
def curves():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))

    cc = read_csv("cc_curves.csv")
    epochs = [int(r["epoch"]) for r in cc]
    axes[0].plot(epochs, [float(r["val_accuracy"]) * 100 for r in cc], "o-",
                 color=COLORS["custom_cnn"], label="validation accuracy")
    axes[0].plot(epochs, [float(r["val_macro_f1"]) * 100 for r in cc], "s--",
                 color="#5b3f86", label="validation macro-F1")
    axes[0].set_title("Custom CNN — continuation run (epochs 17–24)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("percent")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_xticks(epochs)

    for name, label, key in [("vgg_curves.csv", "VGG-16", "vgg16"),
                             ("resnet_curves.csv", "ResNet-18", "resnet18"),
                             ("googlenet_curves.csv", "GoogLeNet", "googlenet")]:
        rows = read_csv(name)
        axes[1].plot([int(r["epoch"]) for r in rows],
                     [float(r["val_accuracy"]) * 100 for r in rows],
                     "o-", label=label, color=COLORS[key])
    axes[1].set_title("Transfer learning — fine-tuning stage")
    axes[1].set_xlabel("fine-tuning epoch")
    axes[1].set_ylabel("validation accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig_curves.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Qwen-VL prompts
def qwen():
    basic = json.loads((ASSETS / "prompt_basic_val_metrics.json").read_text())
    constrained = json.loads((ASSETS / "prompt_constrained_val_metrics.json").read_text())
    test = json.loads((ASSETS / "test_metrics.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    labels = ["basic\n(validation)", "constrained\n(validation)", "constrained\n(test)"]
    acc = [basic["accuracy"] * 100, constrained["accuracy"] * 100, test["accuracy"] * 100]
    f1 = [basic["macro_f1"] * 100, constrained["macro_f1"] * 100, test["macro_f1"] * 100]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.19, acc, 0.36, label="accuracy", color="#7d3c98")
    axes[0].bar(x + 0.19, f1, 0.36, label="macro-F1", color="#c9a0dc")
    for i, (a, f) in enumerate(zip(acc, f1)):
        axes[0].text(i - 0.19, a + 1, f"{a:.1f}", ha="center", fontsize=7)
        axes[0].text(i + 0.19, f + 1, f"{f:.1f}", ha="center", fontsize=7)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("percent")
    axes[0].set_title("Qwen2.5-VL-3B zero-shot: accuracy and macro-F1")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylim(0, 62)

    invalid = [basic["invalid_rate"] * 100, constrained["invalid_rate"] * 100, test["invalid_rate"] * 100]
    bars = axes[1].bar(labels, invalid, color=["#b03a2e", "#2aa876", "#2aa876"])
    for bar, value in zip(bars, invalid):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%",
                     ha="center", fontsize=8)
    axes[1].set_ylabel("invalid outputs (%)")
    axes[1].set_title("Strict-parser invalid rate")
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].set_ylim(0, 65)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig_qwen.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- per-class analysis
def per_class():
    ensemble = read_csv("per_class_metrics_ensemble.csv")
    resnet = {int(r["class_id"]): float(r["f1"]) for r in read_csv("per_class_metrics_resnet18.csv")}
    custom = {int(r["class_id"]): float(r["f1"]) for r in read_csv("per_class_metrics_custom_cnn.csv")}

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    bins = np.linspace(0, 1, 21)
    axes[0].hist([custom[int(r["class_id"])] for r in ensemble], bins=bins, alpha=0.55,
                 label="custom CNN", color=COLORS["custom_cnn"])
    axes[0].hist([resnet[int(r["class_id"])] for r in ensemble], bins=bins, alpha=0.55,
                 label="ResNet-18", color=COLORS["resnet18"])
    axes[0].hist([float(r["f1"]) for r in ensemble], bins=bins, alpha=0.5,
                 label="ensemble", color=COLORS["ensemble"])
    axes[0].set_xlabel("per-class F1")
    axes[0].set_ylabel("number of classes")
    axes[0].set_title("Distribution of per-class F1 (104 classes)")
    axes[0].legend(frameon=False, fontsize=7.5)

    worst = sorted(ensemble, key=lambda r: float(r["f1"]))[:14]
    names = [f'{r["class_name"]} (n={r["support"]})' for r in worst]
    values = [float(r["f1"]) for r in worst]
    y = np.arange(len(worst))
    axes[1].barh(y, values, color="#c0392b", alpha=0.85)
    axes[1].set_yticks(y, names, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("F1")
    axes[1].set_title("Ensemble: lowest-F1 classes")
    for yi, value in zip(y, values):
        axes[1].text(value + 0.02, yi, f"{value:.2f}", va="center", fontsize=6.5)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig_per_class.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- accuracy vs cost
def cost():
    rows = {row["model"]: row for row in read_csv("test_metrics.csv")}
    qwen = json.loads((ASSETS / "test_metrics.json").read_text())
    label = {"custom_cnn": "Custom CNN", "vgg16": "VGG-16", "resnet18": "ResNet-18",
             "googlenet": "GoogLeNet", "ensemble": "Ensemble"}

    def point(ax, key, xytext, arrow=True):
        row = rows[key]
        x = float(row["ms_per_image"])
        y = float(row["test_accuracy"]) * 100
        ax.scatter(x, y, s=110 if key == "ensemble" else 70, color=COLORS[key],
                   marker="D" if key == "ensemble" else "o", zorder=3,
                   edgecolor="white", linewidth=0.8)
        ax.annotate(f"{label[key]}\n{y:.1f}%, {x:.1f} ms", (x, y), xytext=xytext,
                    fontsize=7.2, color="#222222", ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6,
                                    shrinkA=0, shrinkB=4) if arrow else None)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    point(ax, "resnet18", (4.7, 91.2))
    point(ax, "googlenet", (4.7, 75.0))
    point(ax, "vgg16", (12.5, 71.5))
    point(ax, "custom_cnn", (7.6, 59.0), arrow=False)
    point(ax, "ensemble", (34.0, 79.0))

    qx = qwen["avg_seconds_per_image"] * 1000
    qy = qwen["accuracy"] * 100
    ax.scatter(qx, qy, s=90, color=COLORS["qwen"], marker="s", zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.annotate(f"Qwen2.5-VL-3B\n{qy:.1f}%, {qx:.0f} ms", (qx, qy), xytext=(70, 55),
                fontsize=7.2, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4))

    ax.set_xscale("log")
    ax.set_xlabel("inference cost per image, end-to-end (ms, log scale)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy versus inference cost (3,712 test images)")
    ax.set_xlim(4, 800)
    ax.set_ylim(40, 95)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_cost.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- accuracy comparison
def accuracy_compare():
    rows = {r["model"]: r for r in read_csv("test_metrics.csv")}
    qwen = json.loads((ASSETS / "test_metrics.json").read_text())
    order = ["custom_cnn", "vgg16", "googlenet", "resnet18", "ensemble"]
    labels = {"custom_cnn": "Custom CNN", "vgg16": "VGG-16", "googlenet": "GoogLeNet",
              "resnet18": "ResNet-18", "ensemble": "CNN ensemble"}
    names = [labels[k] for k in order] + ["Qwen2.5-VL-3B\n(zero-shot)"]
    acc = [float(rows[k]["test_accuracy"]) * 100 for k in order] + [qwen["accuracy"] * 100]
    f1 = [float(rows[k]["test_macro_f1"]) * 100 for k in order] + [qwen["macro_f1"] * 100]
    colors = [COLORS[k] for k in order] + [COLORS["qwen"]]

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(len(names))
    ax.barh(y + 0.19, acc, 0.36, color=colors, label="test accuracy")
    ax.barh(y - 0.19, f1, 0.36, color=colors, alpha=0.45, label="test macro-F1")
    for yi, (a, f) in enumerate(zip(acc, f1)):
        ax.text(a + 1, yi + 0.19, f"{a:.1f}", va="center", fontsize=7.2)
        ax.text(f + 1, yi - 0.19, f"{f:.1f}", va="center", fontsize=7.2)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("test score (%)")
    ax.set_title("Test accuracy and macro-F1 across all systems")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_accuracy_compare.png", bbox_inches="tight")
    plt.close(fig)


def val_test():
    rows = {r["model"]: r for r in read_csv("test_metrics.csv")}
    qwen = json.loads((ASSETS / "test_metrics.json").read_text())
    order = ["custom_cnn", "vgg16", "googlenet", "resnet18", "ensemble"]
    labels = {"custom_cnn": "Custom CNN", "vgg16": "VGG-16", "googlenet": "GoogLeNet",
              "resnet18": "ResNet-18", "ensemble": "Ensemble"}
    names = [labels[k] for k in order] + ["Qwen-VL"]
    val = [float(rows[k]["val_accuracy_final"]) * 100 for k in order] + [qwen.get("accuracy", 0) * 100]
    test = [float(rows[k]["test_accuracy"]) * 100 for k in order] + [qwen["accuracy"] * 100]
    # Qwen validation accuracy is the constrained-prompt validation score.
    qval = json.loads((ASSETS / "prompt_constrained_val_metrics.json").read_text())["accuracy"]
    val[-1] = qval * 100

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.bar(x - 0.19, val, 0.36, label="validation", color="#8ea9c9")
    ax.bar(x + 0.19, test, 0.36, label="test", color="#2f5f8f")
    for xi, (v, t) in enumerate(zip(val, test)):
        ax.text(xi - 0.19, v + 1.2, f"{v:.1f}", ha="center", fontsize=7)
        ax.text(xi + 0.19, t + 1.2, f"{t:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Validation versus test accuracy (generalisation gap)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_val_test.png", bbox_inches="tight")
    plt.close(fig)


def ensemble_schemes():
    rows = read_csv("ensemble_metrics.csv")
    schemes = [r["scheme"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    x = np.arange(len(schemes))
    for ax, metric, title in [(axes[0], "accuracy", "Accuracy"),
                              (axes[1], "macro_f1", "Macro-F1")]:
        val = [float(r[f"val_{metric}"]) * 100 for r in rows]
        test = [float(r[f"test_{metric}"]) * 100 for r in rows]
        ax.bar(x - 0.19, val, 0.36, label="validation", color="#8ea9c9")
        ax.bar(x + 0.19, test, 0.36, label="test", color="#2f5f8f")
        low = min(val + test) - 1.2
        high = max(val + test) + 1.4
        ax.set_ylim(low, high)
        for xi, (v, t) in enumerate(zip(val, test)):
            ax.text(xi - 0.19, v + 0.12, f"{v:.1f}", ha="center", fontsize=6.6)
            ax.text(xi + 0.19, t + 0.12, f"{t:.1f}", ha="center", fontsize=6.6)
        ax.set_xticks(x, schemes, rotation=15, fontsize=7)
        ax.set_title(f"Ensemble schemes — {title.lower()}")
        ax.set_ylabel(f"{title} (%)")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_ensemble_schemes.png", bbox_inches="tight")
    plt.close(fig)


def f1_box():
    data, labels, colors = [], [], []
    for key, label in [("custom_cnn", "Custom CNN"), ("vgg16", "VGG-16"),
                       ("googlenet", "GoogLeNet"), ("resnet18", "ResNet-18"),
                       ("ensemble", "Ensemble")]:
        rows = read_csv(f"per_class_metrics_{key}.csv")
        data.append([float(r["f1"]) for r in rows])
        labels.append(label)
        colors.append(COLORS[key])
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    box = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="#222222"))
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_ylabel("per-class F1")
    ax.set_title("Per-class F1 distribution (104 classes)")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_f1_box.png", bbox_inches="tight")
    plt.close(fig)


def top_confusions():
    rows = read_csv("top_confused_pairs_ensemble.csv")[:10]
    labels = [f'{r["true_name"]} → {r["pred_name"]}' for r in rows]
    counts = [int(r["count"]) for r in rows]
    pcts = [float(r["pct_of_true_class"]) * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(6.9, 3.4))
    y = np.arange(len(rows))
    ax.barh(y, counts, color="#c0392b", alpha=0.8)
    for yi, (c, p) in enumerate(zip(counts, pcts)):
        ax.text(c + 0.12, yi, f"{c} ({p:.1f}% of class)", va="center", fontsize=6.8)
    ax.set_yticks(y, labels, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) + 3.2)
    ax.set_xlabel("misclassified test images")
    ax.set_title("Ensemble: most frequent confusions")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_top_confusions.png", bbox_inches="tight")
    plt.close(fig)


def model_agreement():
    members = ["custom_cnn", "vgg16", "resnet18", "googlenet"]
    correct = {}
    for member in members:
        rows = read_csv(f"test_predictions_{member}.csv")
        correct[member] = np.array([int(r["correct"]) for r in rows])
    ensemble = [int(r["correct"]) for r in read_csv("test_predictions_ensemble.csv")]
    stack = np.vstack([correct[m] for m in members])
    k = stack.sum(axis=0)
    ens = np.array(ensemble)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={"width_ratios": [1, 1]})
    xs = np.arange(5)
    ens_ok = [int(((k == i) & (ens == 1)).sum()) for i in xs]
    ens_bad = [int(((k == i) & (ens == 0)).sum()) for i in xs]
    axes[0].bar(xs, ens_ok, color="#2aa876", label="ensemble correct")
    axes[0].bar(xs, ens_bad, bottom=ens_ok, color="#c0392b", label="ensemble wrong")
    for xi, (a, b) in enumerate(zip(ens_ok, ens_bad)):
        axes[0].text(xi, a + b + 25, str(a + b), ha="center", fontsize=7)
    axes[0].set_xticks(xs, [str(i) for i in xs])
    axes[0].set_xlabel("number of member CNNs that are correct")
    axes[0].set_ylabel("test images")
    axes[0].set_ylim(0, 2050)
    axes[0].set_title("Per-image agreement among the four members", pad=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

    rn = correct["resnet18"]
    fixed = int(((rn == 0) & (ens == 1)).sum())
    broken = int(((rn == 1) & (ens == 0)).sum())
    axes[1].bar(["fixed\n(RN18 wrong,\nensemble right)", "broken\n(RN18 right,\nensemble wrong)"],
                [fixed, broken], color=["#2aa876", "#c0392b"])
    for xi, v in enumerate([fixed, broken]):
        axes[1].text(xi, v + 2, str(v), ha="center", fontsize=8)
    axes[1].set_ylabel("test images")
    axes[1].set_title("Ensemble change relative to ResNet-18")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_agreement.png", bbox_inches="tight")
    plt.close(fig)


def train_count_f1():
    counts = {int(r["class_id"]): int(r["train_zip_count"])
              for r in csv.DictReader(open(ASSETS / "class_counts.csv"))}
    rows = read_csv("per_class_metrics_ensemble.csv")
    x = np.array([counts[int(r["class_id"])] for r in rows], dtype=float)
    y = np.array([float(r["f1"]) for r in rows])
    r = np.corrcoef(x, y)[0, 1]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.scatter(x, y, s=18, alpha=0.65, color=COLORS["ensemble"], edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlabel("training images for the class (log scale)")
    ax.set_ylabel("ensemble per-class F1")
    ax.set_title("Per-class F1 versus training-set size")
    ax.text(0.03, 0.05, f"Pearson r = {r:.2f} (weak)", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_count_f1.png", bbox_inches="tight")
    plt.close(fig)


def confusion():
    import matplotlib.colors as mcolors

    rows = list(csv.reader(open(ASSETS / "confusion_ensemble_normalized.csv", encoding="utf-8")))
    header = rows[0]
    matrix = np.array([[float(v) for v in row[2:]] for row in rows[1:]])
    n = matrix.shape[0]
    off = matrix.copy()
    np.fill_diagonal(off, 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.3))
    norm = mcolors.PowerNorm(gamma=0.42, vmin=0, vmax=1)
    im = axes[0].imshow(matrix, cmap="magma", norm=norm, interpolation="nearest")
    axes[0].set_title("All predictions (row-normalized)")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    cb.set_ticks([0, 0.01, 0.05, 0.25, 0.5, 1.0])
    cb.set_ticklabels(["0", "1", "5", "25", "50", "100"])
    cb.set_label("% of the true class", fontsize=8)

    norm2 = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=0.06)
    im2 = axes[1].imshow(off, cmap="magma", norm=norm2, interpolation="nearest")
    axes[1].set_title("Off-diagonal only (errors), clipped at 6%")
    cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.02)
    cb2.set_ticks([0, 0.01, 0.03, 0.06])
    cb2.set_ticklabels(["0", "1", "3", "6"])
    cb2.set_label("% of the true class", fontsize=8)

    for ax in axes:
        ax.set_xlabel("predicted class index")
        ax.set_ylabel("true class index")
        ax.grid(False)
        ax.set_xticks(range(0, n, 10))
        ax.set_yticks(range(0, n, 10))
        ax.tick_params(labelsize=7)

    axes[0].annotate("wild geranium (4)", xy=(4.6, 4.6), xytext=(26, 9), fontsize=7.5,
                     color="#ffd9c0",
                     arrowprops=dict(arrowstyle="->", color="#ffd9c0", lw=0.8))
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_confusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    curves()
    qwen()
    per_class()
    cost()
    accuracy_compare()
    val_test()
    ensemble_schemes()
    f1_box()
    top_confusions()
    model_agreement()
    train_count_f1()
    confusion()
    print("figures written")
