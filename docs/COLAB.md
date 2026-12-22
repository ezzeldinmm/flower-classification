# Google Colab setup and notebook order

The notebooks support Colab with mounted Google Drive and the complete local archive. Their saved CPU outputs can be read directly on GitHub. Use a GPU runtime for full training, full backbone inference, and Qwen generation. See [the notebook guide](NOTEBOOKS.md) for the purpose and outputs of each notebook.

## 1. Make the data accessible

Open the [original project folder](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw). The existing notebook configuration expects:

```text
/content/drive/MyDrive/Deep_Learning_Project/
  Copy of DL_Final_Project.zip
  Working Outputs/
    data_profile/
    splits/
    runs/
    evaluation/
    qwen_vl/
    reproducibility/
```

Use the existing folder in My Drive, add an accessible folder shortcut with that name, or change `DRIVE_ROOT` / `DATA_ZIP` in the setup cell to the real mounted location. `SAVED_OUTPUTS` reads completed evidence and `CHECKPOINT_DIR` reads model files. New audit, split, training and inference files go to `RUN_OUTPUTS` (the separate `Notebook Runs` folder).

The complete local copy is under `archive/drive/`. The reorganized local view uses `data/` for saved preparation files, `runs/` for training logs, `results/` for predictions and metrics, and `checkpoints/runs/` for model binaries. The local data ZIP and checkpoint directory link to the unchanged archive. Its dataset ZIP and checkpoint binaries are excluded from Git. A GitHub clone needs access to the original Drive artifacts or a copy uploaded to the expected Drive location. Do not upload several copies of `Working Outputs` because of the submission shortcut.

## 2. Check dependencies

Colab normally includes PyTorch, torchvision, NumPy, pandas, Pillow, and matplotlib. Check the runtime before installing packages. `requirements-cnn.txt` lists the imports; it is not a pinned environment lockfile. Keep torch and torchvision compatible rather than independently upgrading either package.

For Qwen, install the additional packages in the selected GPU runtime if missing:

```python
%pip install transformers accelerate bitsandbytes
```

The source requests APIs available in transformers 4.49 or later. The saved Qwen artifact records `transformers=5.24.1`, `torch=2.14.1+cu130`, Tesla T4, 4-bit NF4, float16 compute, batch size 8, and greedy decoding. Those values describe the historical artifact, not the environment used to assemble this repository. Quantization compatibility depends on the GPU/CUDA/runtime combination. Restart after package changes when Colab requires it.

`gdown` is optional in notebook 06 when explicitly using shared checkpoint links. Mounted-Drive reconstruction does not need that download route.

## 3. Open and run notebooks

Open a notebook from this repository with Colab's **File > GitHub** or **File > Upload notebook**. The rewritten versions include saved CPU outputs. The corresponding originals in [Submission/Notebooks](https://drive.google.com/drive/folders/1Mgsw86-7XhjiJDKhKikDui1vPc7bkSpx) remain preserved separately.

The setup cell detects Colab and mounts Drive. Run notebooks 00 and 01 first when recomputing preparation. Training/inference notebooks expose `RUN_TRAINING`, `RUN_MODEL_INFERENCE`, `RUN_GENERATION`, and `RUN_REPRODUCTION`; all default to `False`. Enable the relevant switch deliberately to run its full stage. A disabled driver has no training output; later comparison cells read the completed saved artifacts.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 00 | `00_Inspect_Drive_Dataset.ipynb` | Verify archive structure, inspect training images, find duplicates, save data profile |
| 01 | `01_Prepare_Data.ipynb` | Save duplicate-aware stratified split, class mapping, training statistics |
| 02 | `02_Custom_CNN.ipynb` | Train, resume, and compare custom CNN variants |
| Optional | `02b_Custom_CNN_v2.ipynb` | Additional candidate source; not part of the saved final result |
| 03 | `03_Transfer_Learning.ipynb` | Train frozen heads, then fine-tune selected layers |
| 04 | `04_Evaluate.ipynb` | Reload selected CNNs, choose post-processing/fusion on validation, evaluate test |
| 05 | `05_QwenVL.ipynb` | Compare validation prompts; evaluate the selected prompt on test |
| 06 | `06_Reproducibility_Check.ipynb` | Reload selected artifacts and reproduce a fixed 20-image inference sample |

To inspect results, read the saved outputs directly in the notebooks. To repeat full inference, use the saved split/checkpoint artifacts and enable the relevant switch. Training uses the separate `RUN_OUTPUTS` location; continuation drivers need their starting checkpoints there. Copy the required run directory from `Working Outputs/runs/` into `Notebook Runs/runs/` before resuming, or configure a fresh run explicitly.

## 4. Training and resume controls

### Custom CNN

`BATCH_SIZE=32`, seed 42, image size 224, AdamW, cross-entropy. The four original experiments use 8 epochs each: `no_augmentation`, `augmentation`, `lower_lr`, and `higher_weight_decay`. The current `RUN_IDS` targets `four_block_continuation`, which depends on the saved four-block epoch-16 checkpoint. Choose the intended run explicitly rather than expecting a fresh full study from one default execution.

The three-block continuation can reach epoch 16. Four-block development includes a 16-epoch run followed by continuation through epoch 24. `MAX_NEW_EPOCHS` limits work per invocation, not the experiment's total epoch budget. Checkpoint files preserve optimizer and random state for resume.

### Transfer learning

The current default is `MODE="smoke"`. For full runs, set:

```python
MODE = "train"
MODEL_IDS = ["vgg16", "resnet18", "googlenet"]
RUN_IDS = ["frozen"]
```

Complete the frozen stage first, then choose `finetune`, `lower_lr`, or `higher_weight_decay`. The latter stages start from the corresponding frozen checkpoint. `MAX_NEW_EPOCHS=2` means rerunning may be needed to complete the configured 3- or 5-epoch schedule. Keep pretrained ImageNet weight downloads enabled for project results.

## 5. Load the actual selected checkpoints

Paths are relative to `Working Outputs`:

```text
runs/custom_cnn/four_block_continuation/epoch_024.pt
runs/transfer_learning/vgg16/finetune/epoch_005.pt
runs/transfer_learning/resnet18/higher_weight_decay/epoch_003.pt
runs/transfer_learning/googlenet/higher_weight_decay/epoch_005.pt
```

Use `FlowerCNN(four_blocks=True)` for the selected custom model and its saved training normalization. For pretrained CNNs, reconstruct the correct torchvision architecture and ImageNet weights, replace the 104-class head, then apply the checkpoint's layer delta using the source loader. Treating a delta as a complete model state will not reconstruct the trained network.

`evaluation/selected_custom_cnn.json` is the final custom selection. The older `runs/custom_cnn/selected_checkpoint.json` points to an early three-block experiment and is retained only as historical evidence. Notebook 04 explicitly uses the later four-block checkpoint.

## 6. Reproduction boundaries

All model/prompt/fusion choices belong on validation. Keep test data for final reporting. The historical notebook-06 report matches 20/20 predictions per member and ensemble. The new local CPU pass separately reloads the selected custom CNN and checks those 20 predictions. Neither check is a complete retraining run. Full ImageNet-backbone reconstruction needs matching base weights; the local CPU pass does not rerun it or Qwen generation.

