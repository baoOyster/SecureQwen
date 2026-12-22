"""Config loading, label sets, and Table 7 verification tests."""
from __future__ import annotations

from src.common import deep_merge, load_config
from src.data.labels import (
    FUNCTION_LEVEL_LABELS,
    LABEL_SETS,
    SOURCE_LEVEL_LABELS,
    VUDENC_TYPES,
    label2id,
)


def test_base_config_loads():
    cfg = load_config("configs/base.yaml")
    assert cfg["seed"] == 42
    assert cfg["tokenizer"]["max_length"] == 2048
    assert cfg["model"]["name"] == "Qwen/CodeQwen1.5-7B"


def test_task_configs_merge_and_pin():
    fn = load_config("configs/function_level.yaml")
    assert fn["num_labels"] == 15
    assert fn["label_set"] == "function_level"
    assert fn["train"]["per_device_train_batch_size"] == 4
    assert fn["data"]["test_size"] == 0.1

    src = load_config("configs/source_code_level.yaml")
    assert src["num_labels"] == 13
    assert src["label_set"] == "source_code_level"
    assert src["train"]["per_device_eval_batch_size"] == 4

    vd = load_config("configs/vudenc.yaml")
    assert vd["num_labels"] == 2
    assert vd["vudenc"]["test_size"] == 0.15


def test_label_set_sizes_and_membership():
    assert len(FUNCTION_LEVEL_LABELS) == 15
    assert len(SOURCE_LEVEL_LABELS) == 13
    assert len(VUDENC_TYPES) == 7
    assert LABEL_SETS["function_level"][-1] == "SAFE"
    assert "CWE-295" in LABEL_SETS["function_level"]
    assert "CWE-77" in LABEL_SETS["source_code_level"]      # not in function set
    assert "CWE-328" in LABEL_SETS["source_code_level"]
    assert "CWE-703" in LABEL_SETS["function_level"]         # not in source set


def test_label2id_bijective():
    for name in ("function_level", "source_code_level", "vudenc"):
        m = label2id(name)
        assert sorted(m.values()) == list(range(len(m)))
        assert len(set(m)) == len(m)


def test_deep_merge_overrides_nested():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_merge(base, {"a": {"b": 10}, "e": 4})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3, "e": 4}
