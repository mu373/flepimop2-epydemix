# flepimop2-epydemix

Epydemix integration for flepimop2. Runs stochastic SIR simulations via [epydemix](https://github.com/epistorm/epydemix).

## Setup

```bash
uv sync
```

## Running a simulation

```bash
uv run flepimop2 simulate examples/config.yaml
```

With verbose output:

```bash
uv run flepimop2 simulate examples/config.yaml -vv
```

Results are saved to `model_output/`.

## Running tests

```bash
uv run pytest tests/ -v
```
