# CI/CD and Testing Process

This document records the testing, automation, branch, pull-request, and deployment work completed during the project. It is not a final project handoff or a description of the final trained model.

## Documentation Structure

The detailed project documentation is stored in `documents/`.

The main documentation files are:

- `README.md` — short project overview and links.
- `INSTALLATION.md` — environment setup.
- `STARTUP.md` — notebooks, scripts, tests, and automation.
- `WORKFLOW.md` — project phases and development process.
- `IMPLEMENTATION_SUMMARY.md` — completed implementation steps.
- `FUTURE_WORK.md` — remaining work and improvements.
- `DATASET_ANALYSIS.md` — dataset findings.
- `DATASET_RESEARCH.md` — alternative dataset research.
- `MODEL_RESEARCH.md` — model alternatives.

The README should remain a short entry point. Detailed setup, workflow, implementation, and future-work information belongs in `documents/`.

## Branch and Commit Strategy

Implementation work was separated into focused branches:

1. `implementation/01-define-problem`
2. `implementation/02-load-and-clean-data`
3. `implementation/03-data-visualization`
4. `implementation/04-train-and-evaluate-model`
5. `implementation/05-save-and-predict`
6. `implementation/06-project-report`
7. `implementation/07-code-modularization`
8. `implementation/08-automation-and-ci`

Each branch contains one coherent change area. Commit messages describe the implementation rather than the full conversation.

Before merging a branch:

1. Review the changed files.
2. Run focused tests.
3. Run the complete test suite.
4. Check `git diff --check`.
5. Commit locally.
6. Push the branch.
7. Open a pull request.
8. Review the GitHub Actions result.
9. Merge only after tests pass.

## Pull Request Process

Pull request descriptions should explain:

- The purpose of the change.
- The files and behavior added.
- How to test the change locally.
- Which risks or limitations remain.
- Whether dataset or model files are required.

The PR for implementation 07 should cover code modularization, shared model/checkpoint code, shared metrics, and coverage configuration.

The PR for implementation 08 should cover unit tests, integration tests, pytest markers, the Bash test runner, GitHub Actions, and optional deployment.

## Code Modularization

The implementation separates reusable behavior from command-line entry points:

- `src/data_loader.py` loads and validates split data.
- `src/preprocessing.py` creates transforms and the PyTorch dataset.
- `src/models.py` creates DenseNet121 and handles checkpoints.
- `src/metrics.py` calculates classification metrics.
- `src/train.py` runs model training.
- `src/evaluate.py` evaluates the test set.
- `src/predict.py` predicts one image.
- `src/visualize_data.py` creates visualizations.

Module separation makes unit tests faster and keeps model construction, metrics, data loading, and CLI behavior easier to maintain.

## Test Strategy

The project uses pytest.

Test categories are:

- **Unit tests:** isolated functions and setup checks.
- **Integration tests:** complete pipeline behavior or temporary real-dataset validation.
- **API tests:** future HTTP API behavior.
- **Client tests:** future prediction UI or client behavior.

The pytest markers are defined in `pytest.ini`.

Run all tests:

```bash
python -m pytest tests -v
```

Run unit tests only:

```bash
python -m pytest tests -m "unit" -v
```

Run integration tests only:

```bash
python -m pytest tests -m "integration" -v
```

Run the complete Bash test sequence:

```bash
bash scripts/run_tests.sh
```

API and client marker placeholders should remain skipped until real API or client code exists.

## Test Data and Dataset Handling

The full chest X-ray dataset belongs in:

```text
data/chest_xray/
```

The dataset is not committed to GitHub. The `.gitignore` rule is:

```gitignore
data/*
!data/README.md
!data/splits.csv
```

Verify an image is ignored with:

```bash
git check-ignore -v "data/chest_xray/train/NORMAL/example.jpeg"
```

Confirm tracked data files with:

```bash
git ls-files data
```

The intended result is only:

```text
data/README.md
data/splits.csv
```

Temporary test data should use pytest `tmp_path`. Synthetic or tiny fixtures are preferred for automated unit and integration tests.

If real images are used locally, the integration tests should skip when the dataset is unavailable. Real medical images must not be committed without confirming privacy, consent, redistribution, and license requirements.

## GitHub Actions

The GitHub Actions workflow is designed to run:

1. Unit tests.
2. Integration tests.
3. Optional deployment after tests pass.

The workflow runs for pull requests and pushes to `main`.

The unit stage can install dependencies and run setup/model checks. The integration stage runs tests that require a larger workflow or local dataset structure.

API and client stages can be added as separate jobs after real implementations exist.

## Render Deployment

Deployment is optional until a Render deploy hook is configured.

The GitHub repository secret name is:

```text
RENDER_DEPLOY_HOOK_URL
```

Add it through:

```text
GitHub repository
→ Settings
→ Secrets and variables
→ Actions
→ New repository secret
```

Paste the Render deploy hook URL as the secret value. Never commit or print the URL.

The workflow should deploy only for a push to `main` and after unit and integration tests succeed.

## Local-to-Git Verification

Before merging or submitting the project:

- Ensure the repository is clean or contains only intentional changes.
- Run the Bash test runner.
- Run or document the full model training workflow.
- Run prediction with a real image and saved model.
- Verify that dataset images are ignored.
- Verify that model weights are ignored.
- Check that no secrets or `.env` files are tracked.
- Review `.github/workflows/ci.yml` on GitHub.
- Confirm that pull requests have passing checks.

## Current Repository State

PR 07 and PR 08 are merged into `main` on GitHub:

- PR 07: `711046e` — merged through `e221074`.
- PR 08: `4a0fba4` — merged through `3c311a8`.
- Local `main` is synchronized with `origin/main`.

Branches 07 and 08 remain available for historical review, but the merged code is already part of `main`.

Verify merge state with:

```bash
git status
git branch --show-current
git log --oneline --decorate -12
git branch -r --contains HEAD
```

Before adding later model or deployment work to `main`, confirm that GitHub Actions can access the repository's test and deployment configuration.

