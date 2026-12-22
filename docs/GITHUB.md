# Prepare the folder for GitHub

The complete local folder includes a preserved archive of dataset, checkpoints, source duplicates, and historical outputs. `.gitignore` keeps `archive/`, checkpoint/data binaries, NumPy arrays, and temporary runtime files out of Git. Small result tables, experiment logs, notebook code, figures, report, and inventories remain available to publish.

## Check the candidate files

From this folder:

```sh
git status --short --untracked-files=all
git check-ignore 'archive/drive/Copy of DL_Final_Project.zip'
git check-ignore 'archive/drive/Working Outputs/runs/custom_cnn/four_block_continuation/epoch_024.pt'
python3 scripts/verify_package.py
```

The original source snapshot is never a Git dependency for browsing the README. A GitHub clone can display the comparisons and read saved evidence. Training and checkpoint reconstruction need the external artifacts described in [Colab setup](COLAB.md).

## Commit and connect your own repository

No remote repository or push is created by this packaging task. After reviewing the files, stage and commit them:

```sh
git add .
git diff --cached --stat
git commit -m "Add flower classification project and experiment results"
```

Create or choose your destination repository on GitHub, then copy its actual remote URL into `git remote add origin`. Push your chosen branch after checking the remote. No guessed account or repository URL is included here.

Do not force-add the archive. GitHub blocks ordinary Git files above 100 MiB; the dataset ZIP is about 1.18 GB. [GitHub documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Attribution and licensing

Keep the original authors credited. The preserved report includes student IDs and an unfilled fifth-member line exactly as supplied. No project license has been invented or applied. Dataset access and pretrained checkpoint terms are separate from the project code.

