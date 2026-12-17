# lit-mlflow


[![Build](https://github.com/twsl/lit-mlflow/actions/workflows/build.yaml/badge.svg)](https://github.com/twsl/lit-mlflow/actions/workflows/build.yaml)
[![Documentation](https://github.com/twsl/lit-mlflow/actions/workflows/docs.yaml/badge.svg)](https://github.com/twsl/lit-mlflow/actions/workflows/docs.yaml)
[![PyPI - Package Version](https://img.shields.io/pypi/v/lit-mlflow?logo=pypi&style=flat&color=orange)](https://pypi.org/project/lit-mlflow/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/lit-mlflow?logo=pypi&style=flat&color=blue)](https://pypi.org/project/lit-mlflow/)
[![Docs with MkDocs](https://img.shields.io/badge/MkDocs-docs?style=flat&logo=materialformkdocs&logoColor=white&color=%23526CFE)](https://squidfunk.github.io/mkdocs-material/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![linting: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![prek](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json)](https://github.com/j178/prek)
[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![Semantic Versions](https://img.shields.io/badge/%20%20%F0%9F%93%A6%F0%9F%9A%80-semantic--versions-e10079.svg)](https://github.com/twsl/lit-mlflow/releases)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-border.json)](https://github.com/copier-org/copier)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)


An [MLflow](https://mlflow.org) callback for the [Lightning Mlflow Logger](https://github.com/Lightning-AI/pytorch-lightning/blob/master/src/lightning/pytorch/loggers/mlflow.py) with explicit control over run metadata, artifacts, and model serialization to give you more control over what actually gets logged compared to `mlflow.autolog`.


## Features

- Logs Lightning training metadata, datasets, metrics, models, and artifacts to MLflow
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

Models are saved with pickle by default. To export a model in MLflow's pickle-free `pt2` format:

```python
callback = MlFlowAutoCallback(serialization_format="pt2")
```

The callback captures the first training batch's first element as the model input (or the batch itself if it is a
tensor). For other batch layouts or multiple positional inputs, select the inputs explicitly:

```python
callback = MlFlowAutoCallback(
    serialization_format="pt2",
    input_example_fn=lambda batch: (batch["features"], batch["mask"]),
)
```

Inputs must be tensors, and the model's `forward` method must support `torch.export`. MLflow's `pt2` format is distinct
from TorchScript; export failures are not silently converted to pickle. PT2 export requires PyTorch 2.4 or newer and
uses the captured shapes, with a dynamic batch dimension where supported.

For a single CPU input, MLflow includes the captured input example in the model artifacts. Multiple inputs and non-CPU
inputs are used for export but do not produce an input example artifact or an MLflow PyFunc flavor.

## Docs

```bash
uv run mkdocs build -f ./mkdocs.yml -d ./_build/ --strict
```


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


## Update template

```bash
copier update --trust -A --vcs-ref=HEAD
```


## Credits

This project was generated with [![🚀 python project template.](https://img.shields.io/badge/python--project--template-%F0%9F%9A%80-brightgreen)](https://github.com/twsl/python-project-template)
