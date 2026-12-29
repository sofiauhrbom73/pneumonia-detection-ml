# Installation Guide

This document describes how to set up the development environment for the Pneumonia Detection – Machine Learning project.

## 1. Prerequisites

The following tools are required:

- Python 3.14.x
- Git
- Visual Studio Code (recommended)
- VS Code Python and Jupyter extensions
- Bash terminal (Git Bash on Windows)

## 2. Clone the Repository

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/sofiauhrbom73/pneumonia-detection-ml.git
cd pneumonia-detection-ml
```

## 3. Create a Virtual Environment

Create an isolated Python environment:

```bash
python -m venv .venv
```

## 4. Activate the Virtual Environment

**Windows – Git Bash:**

```bash
source .venv/Scripts/activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

When activated, `(.venv)` should appear in the terminal prompt.

## 5. Install PyTorch

This project uses PyTorch with CPU support for local development.

Install PyTorch and Torchvision using the official CPU package index:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

GPU acceleration is not required for the initial development and data analysis.

For larger model training tasks, a cloud GPU environment such as Google Colab may be used.

## 6. Install Project Dependencies

Install the remaining dependencies listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The requirements file contains the Python packages used by the project.

## 7. Verify the Installation

Check the installed packages:

```bash
python -m pip list
```

Verify that the main libraries can be imported:

```bash
python -c 'import torch, torchvision, transformers, pandas, numpy, matplotlib, sklearn, PIL, seaborn; print("All imports successful!"); print("PyTorch:", torch.__version__); print("Torchvision:", torchvision.__version__)'
```

Expected output includes:

```text
All imports successful!
PyTorch: [installed version]
Torchvision: [installed version]
```

## 8. Dataset Setup

The chest X-ray dataset is not included in the Git repository.

Download the dataset from Kaggle:

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Follow the dataset instructions and place the extracted files in the project's `data/` directory.

Refer to `data/README.md` for dataset-specific information, if available.

## 9. Working with Jupyter Notebooks

Start Jupyter Notebook from the activated virtual environment:

```bash
jupyter notebook
```

### Using VS Code

1. Install the **Python** and **Jupyter** extensions in VS Code.
2. Open the project in VS Code.
3. Open `notebooks/data_exploration.ipynb`.
4. Click **Select Kernel** in the notebook toolbar.
5. Select **Python (.venv)** from the virtual environment at `.venv/Scripts/python.exe`.
6. If `.venv` is not listed, activate the environment and register it as a Jupyter kernel:

   ```bash
   python -m pip install ipykernel
   python -m ipykernel install --user --name pneumonia-detection-venv --display-name "Python (.venv)"
   ```

   Reload the VS Code window, reopen the notebook, and select **Python (.venv)** again.

The notebook should use the **Python** language mode, not **SQL**. If the language mode is incorrect, click the language selector in the notebook toolbar and choose **Python**.

Run a notebook cell with **Shift+Enter** or the cell's run button.

The initial setup cell uses the standard library and prints a readiness message:

```python
from pathlib import Path
import hashlib

print("Notebook is ready!")
```

## 10. Deactivate the Virtual Environment

When finished working, deactivate the environment:

```bash
deactivate
```

## Notes

- The `.venv/` directory is excluded from Git using `.gitignore`.
- Dataset images and large trained model files should not be committed to GitHub.
- PyTorch is installed separately using the CPU-specific package index.
- Model training requirements may vary depending on the selected architecture and available hardware.

This project is an educational assignment and is not intended for medical research, clinical diagnosis, or medical decision-making.