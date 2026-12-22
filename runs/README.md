# Training runs

`custom_cnn/` and `transfer_learning/` contain the original saved experiment configurations, epoch CSVs, validation metrics and selection metadata. Large `.pt` files live in the separate local [checkpoint folder](../checkpoints/README.md).

Compare runs using validation macro-F1, with validation loss and epoch as training tie-breaks. Continuation logs include only their additional epochs. A fine-tuning log excludes the preceding frozen-stage cost.

The final custom selection is [four-block epoch 24](../results/evaluation/selected_custom_cnn.json). The earlier `custom_cnn/selected_checkpoint.json` is preserved historical evidence and is not the final evaluation selection.
