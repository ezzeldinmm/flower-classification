# Complete local artifacts and provenance

This package keeps the complete project locally and a smaller view ready for GitHub. The existing `Project/` folder remains unchanged.

| Location | Contents | Git handling |
| --- | --- | --- |
| `Notebooks/` | Eight canonical Colab notebook sources | Included |
| `data/` | Saved split IDs, class mapping, normalization and image audit | Included; dataset ZIP excluded |
| `runs/` | Training configurations, epoch logs and validation histories | Included; checkpoints excluded |
| `results/` | Evaluation metrics, predictions, Qwen answers and reproduction evidence | Included; NumPy arrays excluded |
| `checkpoints/` | Local checkpoint access and acquisition guide | README included; binaries excluded |
| `report_figures/` | Presentation figures and editable diagrams | Included |
| `report/` | Original PDF/HTML report, assets, and report scripts | Included |
| `archive/local-project/` | Original local project files | Excluded |
| `archive/drive/` | Original Drive hierarchy, including dataset and every epoch checkpoint | Excluded |

## Inventories

- [Drive inventory](drive-inventory.json): each original ID/path pair, MIME type, expected size, and shortcut target.
- [Source manifest](source-manifest.json): source-to-local destinations, transfer status, and available provider checksums.
- [Local source manifest](local-source-manifest.json): original local file hashes and preserved destinations.
- [Verification report](verification.json): completeness, metric, notebook, link, and Git checks from packaging.

The recursive Drive snapshot has 376 entries: 38 folders and 338 file entries, including one shortcut. Its known file sizes total about 4.75 GB. It includes 119 `.pt` checkpoint files. Inventory totals describe the snapshot, not an ongoing Drive synchronization.

`Submission/Working Outputs` is a Drive shortcut to the root `Working Outputs` folder. The local archive resolves it with a relative directory symlink, so the same 3.55 GB target is stored once. Duplicate notebooks or visual files at different original paths remain represented in the source inventory. Their bytes are preserved at their source paths.

## Download and integrity checks

Files already present locally were reused only when provider MD5 matched local content. Missing raw files were fetched through authenticated Drive file references and downloaded with TLS certificate validation. The 1.18 GB dataset exceeds the connector's 256 MiB transfer limit, so its standard Google Drive large-file download form was used instead. No access settings were changed.

Every file is checked against its expected byte size and provider MD5, plus provider SHA-256 where available. The manifest records local SHA-256 for later verification. Signed download URLs and session cookies are temporary transfer details and are not stored in this repository.

The original `results/reproducibility/artifact_manifest.csv` describes the earlier experiment's Drive-relative artifact selection. It is retained as historical evidence, not presented as a full manifest of this newly organized repository.

## Reacquire artifacts after cloning

Open the [Drive project](https://drive.google.com/drive/folders/1RqPkuIXBNf_ptqkRf8NK6UKU9BeuGSYw), download the dataset ZIP and the complete `Working Outputs` folder, and preserve their expected names. The inventory contains each file's ID and original path to help identify individual files. Access depends on the original Drive sharing permissions.

Downloading only the four selected checkpoints is enough for their reconstruction, but it does not reproduce the complete local archive of all historical runs. Colab execution continues to use mounted Drive paths; see [COLAB.md](COLAB.md).

