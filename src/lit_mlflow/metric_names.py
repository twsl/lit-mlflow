import re

_UNSUPPORTED_MLFLOW_METRIC_NAME_CHARACTERS = re.compile(r"[^a-zA-Z0-9_/. ]+")
_SPACE_SEQUENCES = re.compile(r" +")


def sanitize_mlflow_metric_name(
    name: str,
    replace_whitespace: bool = True,
    replacement_chars: str = "_",
) -> str:
    """Normalize metric names for MLflow.

    Args:
        name: Metric name to normalize.
        replace_whitespace: Whether whitespace sequences should be replaced.
        replacement_chars: Characters used for whitespace replacement.

    Returns:
        Sanitized metric name.
    """
    sanitized = _UNSUPPORTED_MLFLOW_METRIC_NAME_CHARACTERS.sub("", name).strip()
    if replace_whitespace:
        return _SPACE_SEQUENCES.sub(replacement_chars, sanitized)
    return sanitized
