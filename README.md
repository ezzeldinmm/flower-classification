# Flower Classification: CNNs, Transfer Learning, and Qwen-VL

Classifying **104 flower types** with a CNN built from scratch, three ImageNet pretrained networks, and a zero-shot vision-language model. A validation-selected ensemble combines the four CNNs.

**Best selected system:** 88.55% test accuracy and 87.35% macro-F1. **Best single CNN:** ResNet-18 at 87.02% accuracy. The ensemble improves accuracy by 1.54 percentage points, with higher inference cost.

![Final test comparison](assets/diagrams/test-comparison.png)

## Start here

- [Run the notebooks in Google Colab](docs/COLAB.md)
- [Technical report](docs/report/report.pdf) and [assignment requirements](docs/project-requirements.pdf)
- [Complete experiment summary](results/experiment_summary.csv), [CNN test metrics](results/evaluation/test_metrics.csv), and [Qwen test metrics](results/qwen_vl/test_metrics.json)
- [Source and download inventory](docs/ARTIFACTS.md), [verification script](scripts/verify_package.py), and [GitHub preparation](docs/GITHUB.md)
- [Original Drive project](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw)

The notebooks target **Google Colab**. Their saved source copies have no execution outputs; the CSV, JSON, prediction files, and checkpoints document completed historical runs. Packaging and checking these artifacts does not rerun training or establish a newly tested GPU environment.

## Objective and workflow

Compare learning from scratch, transfer learning, zero-shot classification, and prediction fusion under one held-out test protocol. Checkpoints, prompts, post-processing, and ensemble rules are selected using validation data.

![Pipeline](assets/diagrams/pipeline.png)

## Dataset, cleaning, and preprocessing

The Petals to the Metal dataset contains **16,465 images** across 104 classes. The supplied training partition contains 12,753 images; it is split into **10,202 training / 2,551 validation**. The separate **3,712-image test set** is reserved for final evaluation.

### What the raw training data looks like

![Examples from several training classes](assets/figures/training_examples.jpg)

Each folder identifies a numeric class, which is mapped to a flower name. The loader reads images from the ZIP on demand and returns the image tensor with that class ID.

### Cleaning: what was checked and what changed

![Cleaning and duplicate-aware split](assets/diagrams/data-cleaning.png)

1. **Check the archive and labels.** Verify the expected class list, folder structure, and unique image paths. Check that every image can be decoded.
2. **Inspect training image properties.** The audit found RGB images at 192 x 192 and no unreadable training images. There was no corrupt-image removal step to perform.
3. **Find exact duplicates.** Hash the dimensions, RGB format prefix, and decoded pixel bytes, rather than treating different filenames as different visual content. The audit found 11 duplicate pairs with no conflicting labels.
4. **Keep duplicate groups together.** Both members go to training or both go to validation. We retain the images and prevent identical content from leaking across the split.
5. **Save and check the split.** Use stratification and seed 42, then verify no overlapping paths or exact RGB hashes. Save the IDs and class mapping for every model.

These are two actual duplicate groups extracted unchanged from the training archive. Each pair has the same decoded-pixel fingerprint and remains in one saved split:

| Flower class | Image A | Image B | Saved split |
| --- | --- | --- | --- |
| foxglove | ![Duplicate image A](assets/examples/duplicate-1-a.png) | ![Duplicate image B](assets/examples/duplicate-1-b.png) | Training |
| globe thistle | ![Duplicate image A](assets/examples/duplicate-2-a.png) | ![Duplicate image B](assets/examples/duplicate-2-b.png) | Training |

[Image source paths and fingerprints](docs/cleaning-examples.json) record where these examples came from.

### Preprocessing: turn an image into a model input

- Audit: all 12,753 training images were readable, RGB, and 192 x 192. No unreadable training images or conflicting-label exact duplicate groups were found.
- Duplicate policy: 11 exact duplicate pairs were retained, with each group assigned wholly to training or validation. This prevents identical content crossing that boundary; duplicates were not deleted.
- Split: stratified where feasible, seed 42, saved image IDs, and consistent class-to-index mapping.
- Custom CNN: bilinear resize to 224 x 224, scale by 1/255, then normalize using training-only RGB statistics. Mean: `[0.44866, 0.41553, 0.30197]`; std: `[0.27955, 0.24194, 0.26951]`.
- Custom augmentation experiments: random square crop with side 85-100% of the shorter side and horizontal flip. Transfer-learning training uses 90-100% crop and flip. Random augmentation affects training only.
- Pretrained models use architecture-appropriate ImageNet preprocessing. Validation/test transforms are deterministic, except explicitly selected multi-view inference described below.

![Training class distribution](assets/figures/training_class_distribution.png)

![Preprocessing example](assets/figures/preprocessing_example.jpg)

The figure shows an original training image, its resized view, and an augmented training view. Resizing makes batches consistent; cropping and mirroring provide different training views of the same class. Pixel scaling and normalization are numerical operations, so their effect is explained below rather than shown as a normal-color photograph:

```python
image = image.convert("RGB")
image = image.resize((224, 224), Image.Resampling.BILINEAR)
pixels = np.array(image, dtype=np.float32) / 255.0
tensor = torch.from_numpy(pixels).permute(2, 0, 1)
tensor = (tensor - mean) / std
```

`permute` changes height/width/channels into channels/height/width, the format expected by PyTorch. `mean` and `std` come only from the training split. Validation and test do not receive random training augmentation. The selected custom model uses no training augmentation; its separate inference-time flip averaging is described in the results section.

Class counts are unequal. Macro-F1 gives every class equal importance, while accuracy counts every image equally. [Audit evidence](results/data_profile/dataset_profile.json) and [saved splits](results/splits/) provide the details.

## Architectures

### Custom CNN

![Custom CNN architecture](assets/diagrams/custom-cnn.png)

The model starts with random weights. The first three stages use 3 x 3 convolution, BatchNorm, ReLU, and 2 x 2 max pooling. The optional fourth stage adds 256-channel convolution, BatchNorm, and ReLU **without another pooling layer**. Global average pooling summarizes each channel; dropout (`p=0.25`) regularizes the head, followed by 104 raw logits.

The three-block baseline has **106,888 parameters**; the selected four-block network has **415,624**. Training uses AdamW and multiclass cross-entropy. Cross-entropy consumes raw logits; softmax is used when probabilities are needed. Dropout runs only during training. The selected four-block training run used **no training augmentation**.

### ImageNet transfer learning

| Model | Main architectural idea | Frozen stage | Fine-tuned feature layers | Selected test checkpoint |
| --- | --- | --- | --- | --- |
| VGG-16 | Sequential stacks of small convolutions | New `classifier.6` only | `features.24`, `.26`, `.28` plus head | `finetune/epoch_005.pt` |
| ResNet-18 | Residual connections support gradient flow | New `fc` only | `layer4` plus head | `higher_weight_decay/epoch_003.pt` |
| GoogLeNet | Inception branches capture multiple scales | New `fc` only | `inception5a`, `inception5b` plus head | `higher_weight_decay/epoch_005.pt` |

Each head is changed to 104 classes. Early pretrained features are retained while later layers adapt to flowers. Frozen BatchNorm statistics remain fixed. The optimizer receives only trainable parameters. Transfer-learning checkpoints store layer deltas, so loading requires the matching ImageNet backbone and the notebook's `load_delta` function.

## Training settings and experiments

| Setting | Custom CNN | Pretrained CNNs |
| --- | --- | --- |
| Seed / batch size | 42 / 32 | 42 / 32 |
| Learning rates | 0.001, 0.0003 | Frozen 0.001; fine-tuning 0.0001, 0.00003 |
| Weight decay | 0.0001, 0.001 | 0.0001, 0.001 |
| Original schedules | Four baseline experiments, 8 epochs each | Frozen 3 epochs; each fine-tuning variant 5 epochs |
| Additional custom development | Three-block continuation to 16; four-block run to 16, then continuation to 24 | Not applicable |
| Selection | Validation macro-F1; training ties use lower validation loss, then earlier epoch | Same training ranking |

Learning rate controls update size. A smaller rate protects useful pretrained features during fine-tuning. Weight decay discourages large weights. These are limited experiments, not proof that the settings are globally optimal; dropout and batch size were not independently swept.

![Validation experiment comparison](assets/diagrams/validation-experiments.png)

| Model | Experiment | Val accuracy | Val macro-F1 | Best epoch | Logged train seconds |
| --- | --- | --- | --- | --- | --- |
| Custom 3-block | augmentation | 31.75% | 17.12% | 7 | 463.0 |
| Custom 3-block | higher_weight_decay | 32.03% | 17.17% | 7 | 465.0 |
| Custom 3-block | lower_lr | 25.75% | 9.42% | 7 | 464.0 |
| Custom 3-block | no_augmentation | 32.22% | 17.95% | 7 | 490.4 |
| vgg16 | finetune | 81.65% | 79.70% | 5 | 407.9 |
| vgg16 | frozen | 72.95% | 72.47% | 3 | 219.6 |
| vgg16 | higher_weight_decay | 77.89% | 76.67% | 3 | 415.3 |
| vgg16 | lower_lr | 80.05% | 78.97% | 5 | 419.0 |
| resnet18 | finetune | 86.12% | 85.34% | 5 | 275.0 |
| resnet18 | frozen | 75.46% | 73.35% | 3 | 155.0 |
| resnet18 | higher_weight_decay | 85.57% | 85.68% | 3 | 276.3 |
| resnet18 | lower_lr | 84.99% | 83.99% | 5 | 276.1 |
| googlenet | finetune | 82.36% | 81.54% | 4 | 288.7 |
| googlenet | frozen | 71.85% | 66.21% | 3 | 174.0 |
| googlenet | higher_weight_decay | 82.75% | 81.65% | 5 | 288.9 |
| googlenet | lower_lr | 80.01% | 77.71% | 5 | 289.3 |

Values above come from each experiment's **best logged validation epoch**. Logged training seconds exclude validation and do not add the preceding frozen stage to a fine-tuning run. Continuation logs cover only their additional epochs; the full [experiment CSV](results/experiment_summary.csv) preserves those distinctions.

The custom hyperparameter sweep concerns the **three-block baseline**. The four-block model was a separate depth/continuation experiment, not an independent full sweep. At a matched 16-epoch cap, validation macro-F1 was 27.66% for three blocks versus 40.72% for four. Continuing four blocks to epoch 24 reached 45.80% before post-processing. [Depth comparison](results/runs/custom_cnn/four_block_no_augmentation/depth_comparison.json).

The optional `02b_Custom_CNN_v2.ipynb` source is included. It was not an evaluated candidate in the saved final selection and has no completed run artifacts in this snapshot.

![Original custom CNN training and validation curves](results/runs/custom_cnn/learning_curves.png)

![Selected model validation development](assets/figures/fig_curves.png)

The custom curve panel covers continuation epochs 17-24; the original logs remain available under `results/runs/`.

## Final test comparison

| System | Test accuracy | Test macro-F1 | ms / image | Parameters |
| --- | --- | --- | --- | --- |
| Custom CNN (4-block) | 55.25% | 47.86% | 6.2 | 415,624 |
| VGG-16 | 82.22% | 80.00% | 9.8 | 134,686,632 |
| ResNet-18 | 87.02% | 85.39% | 6.3 | 11,229,864 |
| GoogLeNet | 84.46% | 81.70% | 6.6 | 5,706,504 |
| CNN ensemble (weighted_prob) | 88.55% | 87.35% | 28.9 | 152,038,624 |
| Qwen2.5-VL-3B (zero-shot) | 48.63% | 38.68% | 275.9 | 3B checkpoint |

CNN timings include decoding, preprocessing, forward inference, and softmax in one T4 run. Qwen used a separate T4 generation run. Treat them as measurements of these runs, not a controlled universal hardware benchmark. The ensemble parameter total sums members; it is not a new trained backbone.

The custom result includes validation-selected horizontal-flip TTA and class-prior correction (`tau=0.45`). TTA averages original/mirrored probabilities; prior correction adjusts `log(p) - tau * log(training_class_prior)`, followed by normalization. Plain custom validation macro-F1 was 45.80%; selected post-processing reached 47.38%. Transfer-learning models were evaluated plain.

## Ensemble learning

![Ensemble probability fusion](assets/diagrams/ensemble.png)

The ensemble combines **probabilities**, not network weights. Member weights are their validation macro-F1 scores, normalized to sum to one:

```python
w = np.asarray(weights, dtype=np.float64)
combined = np.tensordot(w / w.sum(), stacked_probabilities, axes=1)
predicted_class = combined.argmax(axis=1)
```

| Fusion rule | Val macro-F1 | Test accuracy | Test macro-F1 | Selected |
| --- | --- | --- | --- | --- |
| equal_prob | 86.51% | 88.60% | 87.57% | False |
| weighted_prob | 87.22% | 88.55% | 87.35% | True |
| log_prob | 86.63% | 88.82% | 88.08% | False |
| majority_vote | 86.49% | 88.74% | 87.44% | False |

Weighted fusion won on validation and remained the headline test choice. Log-probability fusion has a higher test score, but replacing the choice after seeing test results would use test data for selection. The weak custom member may provide different predictions; no leave-one-member-out ablation proves its individual contribution.

## Qwen-VL: zero-shot prompting

Checkpoint: **`Qwen/Qwen2.5-VL-3B-Instruct`**. No flower-specific fine-tuning or adapter training was performed. A basic prompt asks for the flower name; the constrained prompt supplies all 104 allowed names and requests exactly one label.

| Prompt | Split | Accuracy | Macro-F1 | Invalid rate |
| --- | --- | --- | --- | --- |
| prompt_basic | Validation | 38.02% | 28.84% | 54.14% |
| prompt_constrained | Validation | 48.53% | 39.28% | 2.04% |
| prompt_constrained | Test | 48.63% | 38.68% | 2.59% |

The parser lowercases, collapses whitespace, and strips edge punctuation/quotes. Anything not exactly matching an allowed cleaned class name counts as **incorrect**, including invalid answers. The constrained prompt was selected on validation before the test run.

Recorded setup: Tesla T4, 4-bit NF4, float16 compute, batch 8, greedy decoding, maximum 16 new tokens, about 2.75 GB peak allocated GPU memory. Generation cost was about 276 ms/image on test. [Prompt selection](results/qwen_vl/selected_prompt.json).

## Error analysis and reproducibility

![Ensemble confusion matrix](assets/figures/confusion_ensemble.png)

![Misclassified ensemble examples](assets/figures/misclassified_ensemble.jpg)

![Correct ensemble examples](assets/figures/correct_ensemble.jpg)

The ensemble correctly classified 3,287 of 3,712 test images. Its most frequent ordered confusion was **windflower to wild geranium (8 images)**. Similar petals, color, background, and rare-class support are plausible failure factors, not experimentally isolated causes. Per-class metrics and confusion tables are in [evaluation results](results/evaluation/).

A saved fresh-runtime check reloaded four selected checkpoints, verified hashes, and matched every CNN and the ensemble on **20 fixed images (20/20)**. This checks inference reproduction on a sample; it does not reproduce full training or validate every test probability. [Saved summary](results/reproducibility/summary.json).

Limitations include one training seed, a small parameter sweep, unequal class support, partial backbone fine-tuning, strict Qwen parsing, and no ensemble-member ablation. RNN/LSTM are not used in this image project.

## Repository and complete local archive

```text
flower-classification/
  README.md
  notebooks/                 Eight Colab source notebooks
  assets/                    Figures and editable diagrams
  results/                   Small saved evidence and experiment logs
  docs/                      Setup, report, inventories, requirements
  scripts/                   Documentation builder and verification
  archive/                   Complete local sources; excluded from Git
    local-project/           Original local Project snapshot
    drive/                   Complete original Drive hierarchy
      Copy of DL_Final_Project.zip
      Working Outputs/       Includes all epoch checkpoints
      Submission/            Original submission and shortcut
```

`archive/` keeps all files locally; it is excluded from Git along with checkpoint/data binaries. The tracked inventory records Drive IDs, original paths, local destinations, checksums, and shortcut relationships. The old `runs/custom_cnn/selected_checkpoint.json` is historical and points to an early three-block run. **Final evaluation selection is recorded by `evaluation/selected_custom_cnn.json`**, which points to four-block epoch 24. Original artifacts are preserved unchanged.

## Authors and provenance

The original report credits Ezz ElDin Muhammed, Omar Mohamed, Marwan Osama, and Wassim Amr. Existing names and student IDs remain in the preserved report. Its fifth-member field is blank; this package does not invent a contributor. No project license has been selected; dataset and pretrained model terms remain separate.

All displayed numbers derive from saved project artifacts. The source report and requirements are retained for provenance; documentation notes historical limitations rather than claiming every original submission condition is satisfied.
