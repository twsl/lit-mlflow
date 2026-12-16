import re

_UNSUPPORTED_MLFLOW_METRIC_NAME_CHARACTERS = re.compile(r"[^a-zA-Z0-9_/. ]+")
_SPACE_SEQUENCES = re.compile(r" +")


def sanitize_mlflow_metric_name(name: str) -> str:
    """Normalize metric names for MLflow using underscores as separators."""
    sanitized = _UNSUPPORTED_MLFLOW_METRIC_NAME_CHARACTERS.sub("", name).strip()
    return _SPACE_SEQUENCES.sub("_", sanitized)
