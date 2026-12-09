# Team README file

## How to use

Reproduce the env with `uv`. Repo has the following files

```
pyproject.toml
uv.lock
```

Then simply run the following

```sh
uv sync
uv run project.py # or something similar
```

to reconcile project's `venv` with `pyproject.toml`.

## Starting from scratch

**Important**

Make sure you're working on a branch. Clone repo, then

```sh
uv venv

uv pip install -r requirements.txt

mkdir checkpoints

source .venv/bin/activate
```

### Training

```sh
python train.py
```