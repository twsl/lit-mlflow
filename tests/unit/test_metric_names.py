import pytest

from lit_mlflow import sanitize_mlflow_metric_name


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("device_id: 0/utilization.gpu (%)", "device_id_0/utilization.gpu"),
        ("  gpu   metrics  ", "gpu_metrics"),
        ("rank_0/device.id", "rank_0/device.id"),
    ],
)
def test_sanitize_mlflow_metric_name(value: str, expected: str) -> None:
    assert sanitize_mlflow_metric_name(value) == expected


def test_sanitize_mlflow_metric_name_without_whitespace_replacement() -> None:
    assert sanitize_mlflow_metric_name("gpu   metrics", replace_whitespace=False) == "gpu   metrics"


def test_sanitize_mlflow_metric_name_with_custom_replacement_chars() -> None:
    assert sanitize_mlflow_metric_name("gpu   metrics", replacement_chars="-") == "gpu-metrics"
