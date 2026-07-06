# BPE from scratch

Working through [BPE from scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html).

You write the tokenizer in `bpe.py`; tests go in `tests/`. `tiktoken` and `regex` are
available for comparing your output against GPT-2's tokenizer.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). The virtualenv lives in `.venv/`.

```sh
uv sync            # install deps (already done once during setup)
```

## Run

```sh
uv run python bpe.py       # run your module
uv run pytest              # run tests
```

Or activate the venv so Zed / your editor picks up the interpreter:

```sh
source .venv/bin/activate
```

## Layout

- `bpe.py`      — your BPE implementation (empty; you drive this)
- `tests/`      — your tests
- `data/`       — put `the-verdict.txt` or other training text here
