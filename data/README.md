# Data

`data_profile/` contains the training-image audit, class counts, dimensions, unreadable-image checks and exact-duplicate groups. `splits/` contains the shared train/validation IDs, class mapping and training-only normalization.

The raw dataset ZIP is external to Git. Locally, `Copy of DL_Final_Project.zip` links to the preserved archive. After cloning, restore that file here or set `FLOWER_DATA_ZIP` to its actual location. On Colab, the notebooks use the mounted Drive path described in [setup](../docs/COLAB.md).

The official test images remain separate. Do not regenerate a different split for each model.
