# Uploading this project to GitHub

The repository is already arranged as a GitHub project. After downloading and unzipping it, open a terminal in the project root.

## 1. Create an empty repository on GitHub

Create a new repository without adding another README, `.gitignore`, or license, because those project files are already present here.

## 2. Initialize the local repository

```bash
git init
git add .
git commit -m "Initial release of LR-TFIM Gaussian variational code"
```

## 3. Connect it to GitHub

Replace `<YOUR-REPOSITORY-URL>` with the URL shown by GitHub:

```bash
git branch -M main
git remote add origin <YOUR-REPOSITORY-URL>
git push -u origin main
```

## 4. Before making the repository public

Check the following:

- confirm that the author list in `CITATION.cff` is what you want to publish;
- decide which software license, if any, you want to add;
- make sure no private cluster paths, credentials, tokens, or unpublished files were added later;
- verify `python run.py validate` and `python run.py analysis` in a clean environment;
- if you later track regenerated `R`-parameter archives or substantially larger datasets, consider Git LFS or a separate data archive.

The currently tracked alpha=2.50 reference dataset consists of plain-text observable tables and is small enough for ordinary Git tracking.
