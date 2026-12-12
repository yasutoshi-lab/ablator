"""`export --format adapter` writes the task type PEFT reads (issue #675).

PEFT reads `task_type` by its `TaskType` member name and refuses `CausalLM`, so the adapter the export wrote could not
be loaded with `PeftModel.from_pretrained`. Run on the CPU with the tiny model the fixture builds.
"""

import json

import pytest
import torch
from safetensors.torch import save_file

from ablator import manifest as manifest_mod
from ablator.cli import main


def _exported(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base = tmp_path / "base"
    model.save_pretrained(base)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(base)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    edit = {"arm": "test", "kernel": {}, "norm_mode": "none", "alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1,
            "rank_trials": [{"rank": 1}]}
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"}, edit=edit)
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    r = torch.zeros(int(model.config.hidden_size), dtype=torch.float32)
    r[0] = 1.0
    save_file({"direction": r}, run_dir / "direction" / "direction.safetensors")
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--format", "adapter"]) == 0
    return base, run_dir / "adapter"


def test_the_adapter_config_names_the_task_type_by_its_peft_name(tmp_path, tiny_model_and_tokenizer):
    _base, adapter = _exported(tmp_path, tiny_model_and_tokenizer)
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["task_type"] == "CAUSAL_LM" and config["peft_type"] == "LORA"


def test_peft_loads_the_exported_adapter(tmp_path, tiny_model_and_tokenizer):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    base, adapter = _exported(tmp_path, tiny_model_and_tokenizer)
    loaded = peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), str(adapter))
    assert loaded.peft_config["default"].task_type == "CAUSAL_LM"
