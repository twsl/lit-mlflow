# lit-mlflow


[![Build](https://github.com/twsl/lit-mlflow/actions/workflows/build.yaml/badge.svg)](https://github.com/twsl/lit-mlflow/actions/workflows/build.yaml)
[![Documentation](https://github.com/twsl/lit-mlflow/actions/workflows/docs.yaml/badge.svg?branch=main&event=workflow_run)](https://github.com/twsl/lit-mlflow/actions/workflows/docs.yaml)
<!--- [![PyPI - Package Version](https://img.shields.io/pypi/v/lit-mlflow?logo=pypi&style=flat&color=orange)](https://pypi.org/project/lit-mlflow/) -->
<!--- [![PyPI - Python Version](https://img.shields.io/pypi/pyversions/lit-mlflow?logo=pypi&style=flat&color=blue)](https://pypi.org/project/lit-mlflow/) -->
[![Docs with Zensical](https://img.shields.io/badge/Zensical-docs?style=flat&logo=zensical&logoColor=white&color=%23526CFE)](https://zensical.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![linting: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![prek](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json)](https://github.com/j178/prek)
[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![Semantic Versions](https://img.shields.io/badge/%20%20%F0%9F%93%A6%F0%9F%9A%80-semantic--versions-e10079.svg)](https://github.com/twsl/lit-mlflow/releases)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-border.json)](https://github.com/copier-org/copier)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/twsl/lit-mlflow/blob/main/LICENSE)


An [MLflow](https://mlflow.org) callback for the [Lightning Mlflow Logger](https://github.com/Lightning-AI/pytorch-lightning/blob/master/src/lightning/pytorch/loggers/mlflow.py) with explicit control over run metadata, artifacts, and model serialization to give you more control over what actually gets logged compared to `mlflow.autolog`.


## Features

- Logs Lightning training metadata, datasets, metrics, models, and artifacts to MLflow
- Logs rank-zero environment tags for accelerator, distributed state, strategy, node count, devices per node, and world size
- Supports pickle and MLflow PT2 model serialization
- Works with the standard Lightning `MLFlowLogger`


## Installation

With `pip`:
```bash
python -m pip install lit-mlflow
```

With [`uv`](https://docs.astral.sh/uv/):
```bash
uv add lit-mlflow
```


## How to use it
Use `MlFlowAutoCallback` with Lightning's standard MLflow logger instead of `mlflow.autolog()`:

```python
import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger

from lit_mlflow import MlFlowAutoCallback

trainer = pl.Trainer(
    logger=MLFlowLogger(
        experiment_name="lit-mlflow",
        tracking_uri="http://127.0.0.1:5000",
    ),
    callbacks=[MlFlowAutoCallback()],
)
```

Do not combine the callback with `mlflow.pytorch.autolog()`. Both integrations manage Lightning callbacks and model
export, so pre-enabled MLflow PyTorch autologging is rejected during setup.

`MLFlowLogger` owns metrics, terminal run status, and Lightning checkpoint artifacts.
Configure metric frequency with `Trainer(log_every_n_steps=...)` and `self.log(...)`.
Callback `log_model` controls only the final in-memory model serialized as an MLflow model.

Models are saved with pickle by default. To disable model serialization or signature inference:

```python
callback = MlFlowAutoCallback(log_model=False)
callback = MlFlowAutoCallback(log_model_signatures=False)
```

Set `registered_model_name` to create an MLflow 3 logged model and register a model version from the completed run:

```python
callback = MlFlowAutoCallback(registered_model_name="forecasting-model")
```

The registry version links to the same `MLFlowLogger` run and preserves the exported signature, format, and input
example. Early-stopping result metrics are associated with the exported logged model when model logging succeeds.

Dataset metadata logging is enabled by default and can be disabled with `log_dataset=False`. It is best-effort and does
not interrupt training when a custom loader does not expose a conventional `.dataset`.

To export a model in MLflow's pickle-free `pt2` format:

```python
callback = MlFlowAutoCallback(serialization_format="pt2")
```

The callback resolves positional model inputs from the training batch using the `forward` signature, or from
`LightningModule.example_input_array`. For custom batch layouts or multiple positional inputs, select inputs explicitly:

```python
callback = MlFlowAutoCallback(
    serialization_format="pt2",
    input_example_fn=lambda batch: (batch["features"], batch["mask"]),
)
```

Captured tensors are detached, copied to CPU, and used to infer MLflow input/output signatures for both pickle and PT2.
PT2 requires `log_model_signatures=True` and `forward` must support `torch.export`. PT2 requires PyTorch 2.4 or newer and
uses captured shapes with a dynamic batch dimension where supported. Failed PT2 export emits a warning, falls back to
pickle, and preserves a valid signature/input example when available.

For a single CPU input, MLflow stores an input example artifact. Multiple inputs and non-CPU inputs are still used for
export but may not produce an MLflow PyFunc flavor.

Each run records accelerator, device-count, and distributed-environment tags from global rank zero.

### Checkpoints

Configure checkpoint artifacts on the standard logger; callback does not add a second checkpoint mechanism:

```python
logger = MLFlowLogger(
    experiment_name="lit-mlflow",
    tracking_uri="http://127.0.0.1:5000",
    log_model=True,
)
```

`log_model=True` uploads selected checkpoints according to Lightning's `ModelCheckpoint` configuration, while
`log_model="all"` uploads every saved checkpoint. The callback does not add a second checkpoint mechanism.

The logger and callback flags are independent. Both artifact types can be enabled together:

```python
logger = MLFlowLogger(
    experiment_name="lit-mlflow",
    tracking_uri="http://127.0.0.1:5000",
    log_model=True,  # Lightning checkpoint artifacts
)
callback = MlFlowAutoCallback(
    log_model=True,  # Final in-memory MLflow model
)
```

Here `MLFlowLogger` produces `.ckpt` artifacts through its standard `ModelCheckpoint` integration, while the callback
exports the final in-memory module under the `model` artifact path.

## Run the example

```bash
uv run python notebooks/example.py
```

The example uses the standard Lightning `MLFlowLogger`. Set `--experiment-name` to choose another MLflow experiment.

### Run on Databricks


The Databricks Asset Bundle provides a serverless job (`example`) and a job-cluster job (`example_cluster`) for `notebooks/example.ipynb`. After configuring Databricks CLI authentication, validate and deploy the bundle, then run either job:

```bash
databricks bundle validate
databricks bundle deploy
databricks bundle run example
databricks bundle run example_cluster
```

The cluster job defaults to Azure `Standard_D4ds_v5`. For AWS, set `cluster_node_type_id` in `databricks.yml` to `i3.xlarge`. Ensure the VM type is available in your cloud and region.

## Tests

Docker must be running. The integration suite uses testcontainers to start an MLflow server and verify remote tracking and
artifact storage.

```bash
uv run pytest -c pyproject.toml --benchmark-disable
```

## Docs

```bash
uv run zensical build --clean --strict
```

## Update template

```bash
copier update --trust -A --vcs-ref=HEAD
```

The generated SPEC 0 workflow updates dependency floors and GitHub Actions files.
Configure a repository secret named `PAT` with permission to update workflows so the automated pull request can be created.
The optional Copier auto-update workflow uses the same secret.

## Credits

This project was generated with [![🚀 python project template.](https://img.shields.io/badge/python--project--template-%F0%9F%9A%80-brightgreen)](https://github.com/twsl/python-project-template)
