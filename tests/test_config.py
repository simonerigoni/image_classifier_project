"""Unit tests of the config module."""

import runpy

import pytest

from src import config


def test_config_defaults():
    assert config.PROJECT_NAME == "image_classifier_project"
    assert config.DEFAULT_NETWORK == "vgg16"
    assert config.DEFAULT_TOP_K == 5
    assert config.DEFAULT_HIDDEN_UNITS == 1024
    assert config.DATA_FOLDER == "data/"
    assert config.TRAIN_FOLDER.endswith("flowers/train")
    assert config.CHECKPOINT_FILENAME.endswith("checkpoint.pth")


# Printed by `python -m src.config`, in definition order.
CONSTANTS = [
    "PROJECT_NAME",
    "DATA_FOLDER",
    "TRAIN_FOLDER",
    "TEST_FOLDER",
    "VALID_FOLDER",
    "TEST_IMAGE",
    "CHECKPOINT_FILENAME",
    "CATEGORY_FILENAME",
    "DEFAULT_NETWORK",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_HIDDEN_UNITS",
    "DEFAULT_EPOCHS",
    "DEFAULT_TOP_K",
    "DEFAULT_GPU",
]


def test_python_dash_m_prints_constants(capsys: pytest.CaptureFixture[str]) -> None:
    """python -m src.config prints each constant's name and value."""
    namespace = runpy.run_module("src.config", run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    expected = ["Config"] + [f"{name} = {namespace[name]!r}" for name in CONSTANTS]
    assert lines == expected
