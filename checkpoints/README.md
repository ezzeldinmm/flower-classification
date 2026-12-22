# Checkpoints

Model binaries are kept locally and on [Drive](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw), outside Git. The local `runs/` link points to the preserved `Working Outputs/runs/` directory. After cloning, copy that directory here, retaining the `runs/` prefix, or edit `CHECKPOINT_DIR` in notebook setup.

| Model | Selected path relative to this folder |
| --- | --- |
| Custom CNN | `runs/custom_cnn/four_block_continuation/epoch_024.pt` |
| VGG-16 | `runs/transfer_learning/vgg16/finetune/epoch_005.pt` |
| ResNet-18 | `runs/transfer_learning/resnet18/higher_weight_decay/epoch_003.pt` |
| GoogLeNet | `runs/transfer_learning/googlenet/higher_weight_decay/epoch_005.pt` |

Pretrained-model files store trained-layer deltas; reconstruct the matching ImageNet base before applying them. See [Colab setup](../docs/COLAB.md) for full reconstruction and continuation prerequisites.
