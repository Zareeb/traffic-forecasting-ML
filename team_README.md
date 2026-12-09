# Team README

## Getting started

Make sure Git and uv are installed.

Clone the repository using SSH:

```sh
git clone git@github.com:Zareeb/cs549-traffic-forecasting.git
```

Alternatively, clone using HTTPS if SSH is not configured:

```sh
git clone https://github.com/Zareeb/cs549-traffic-forecasting.git
```

## Environment setup

The repository includes:

- `pyproject.toml`
- `uv.lock`
- `requirements.txt`

Reproduce the project's environment:

```sh
uv sync --locked
```

Create the required directories:

```sh
mkdir checkpoints
```

## Training

```sh
uv run train.py
```

You don't need to commit/push your local changes. Report experimental results in your assigned GitHub issue or via Discord