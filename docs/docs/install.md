# Install

## Local installation

Make sure to run `flyvis` in your active python environment.

### Option 1: Install from PyPI

```bash
pip install flyvis
```

> `flyvis` is tested on Linux for python 3.9, 3.10, 3.11, 3.12. It also runs on Windows; see
> [Windows](#windows) below.

### Option 2: Install from source

1. Clone the repository: `git clone https://github.com/TuragaLab/flyvis.git`
2. Navigate to the repo: `cd flyvis`
3. Install in developer mode: `pip install -e .`

For development, documentation, or to run examples, you can install additional dependencies:
- `pip install -e ".[dev,examples,docs]"`


## Download pretrained models

After installation, download the pretrained models by running:

```
flyvis download-pretrained
```

## Set environment variables

`flyvis` uses environment variables for configuration. These can be set using a `.env` file or manually.

### Option 1: Using .env file

Create a `.env` file in one of these locations (in order of precedence):

1. Your current working directory (where you run your scripts)
2. The root directory of your project
3. Any parent directory of your working directory

Example `.env` file contents:
```bash
# Set your preferred data directory (default: './data' relative to package directory)
FLYVIS_ROOT_DIR='path/to/your/data'
```

### Option 2: Setting environment variables manually

You can also set the environment variables directly in your shell:

```bash
export FLYVIS_ROOT_DIR='path/to/your/data'
```

> Note: The data directory is where `flyvis` will store downloaded models, cached data, and other files. If `FLYVIS_ROOT_DIR` is not set, it defaults to a `data` folder in the package directory.

On Windows, use the syntax of your shell instead of `export`:

```bat
:: Command Prompt
set FLYVIS_ROOT_DIR=C:\path\to\your\data
```

```powershell
# PowerShell
$env:FLYVIS_ROOT_DIR = "C:\path\to\your\data"
```

## Windows

`flyvis` runs on Windows 10/11 with a standard Python virtual environment; conda is not required.

1. Install a supported Python (3.9-3.12) from [python.org](https://www.python.org/downloads/windows/).
   `flyvis` does not support 3.13 or newer, so if several versions are installed, pick one explicitly
   with the `py` launcher.
2. Create and activate an environment, then install:

    ```bat
    py -3.12 -m venv .venv
    .venv\Scripts\activate
    pip install flyvis
    ```

3. Download the pretrained models with `flyvis download-pretrained`, as above.

### Known issue: `PermissionError: [WinError 32]` on first use

With `datamate` 1.0.0 (the current release), the first time a network is initialized `flyvis` fails
while caching the connectome:

```
PermissionError: [WinError 32] The process cannot access the file because it is being used by another process: '...\data\connectome\...\*.h5'
```

`datamate` deletes an HDF5 file while it still holds it open, which Linux allows and Windows does
not. This is fixed on `datamate`'s main branch but not yet in a release. Until it is, install
`datamate` from GitHub after installing `flyvis` (requires [Git for Windows](https://git-scm.com/download/win)):

```bat
pip install --force-reinstall --no-deps "datamate @ git+https://github.com/flyvis/datamate"
```

Without Git, you can instead patch the installed copy
(`.venv\Lib\site-packages\datamate\io.py`) so the handle is closed before the file is deleted:

- in `_write_h5`, set `f = None` before the `try:` and add `if f is not None: f.close()` as the first
  statement of the `except Exception:` block;
- in `_extend_h5`, call `f.close()` immediately before `_override_to_chunked(path, val)`.

If a previous attempt failed, delete the partially written folder under `data\connectome\` before
trying again.

### GPU (optional)

`pip install flyvis` installs the CPU build of PyTorch on Windows. For an NVIDIA GPU, replace it with a
CUDA build from the [PyTorch install selector](https://pytorch.org/get-started/locally/), choosing the
CUDA version your driver supports (`nvidia-smi` shows it), for example:

```bat
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

`flyvis` uses the GPU automatically when `torch.cuda.is_available()` is `True`.

## Training new models

For training new models with custom settings, the following command will create a default config in your current working directory to be able to create overrides.

```bash
flyvis init-config
```

See the config [hydra config docs](reference/hydra_default_config.md) for more details.
