"""Issue #391: the card publish writes goes up as the repo's README.md, and a base's README.md is not carried."""

import json

import torch
from safetensors.torch import save_file
from tests.test_publish_gate import FakeApi, handed, hub_for, manifest, write_manifest

from ablator import publish
from ablator.shard_export import export_by_shard


def test_the_card_goes_up_as_the_repo_card(tmp_path):
    write_manifest(tmp_path, manifest())
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "config.json").write_text("{}", encoding="utf-8")
    api = FakeApi()
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(api, False), existing=[])
    assert publish.REPO_CARD_NAME == "README.md"
    assert "README.md" in api.took and publish.CARD_NAME not in api.took
    assert result["card_put_in_the_repo_as"] == "README.md"
    assert (tmp_path / publish.CARD_NAME).exists()


def test_a_card_in_the_artifacts_is_left_out_of_the_upload(tmp_path):
    """PR #430 review round 2: an earlier export's base card stays on disk and does not replace the card."""
    write_manifest(tmp_path, manifest())
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "config.json").write_text("{}", encoding="utf-8")
    base_card = tmp_path / "artifacts" / "README.md"
    base_card.write_text("# base model", encoding="utf-8")
    api = FakeApi()
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(api, False), existing=[])
    assert result["refused"] is False
    assert result["artifact_cards_left_out_of_the_upload"] == ["README.md"]
    assert sorted(api.took) == handed("config.json")
    assert result["sha256"]["README.md"] == publish.hash_file(tmp_path / publish.CARD_NAME)
    assert base_card.exists()


def test_the_shard_export_does_not_copy_the_base_card(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    tensors = {"model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8),
               "model.embed_tokens.weight": torch.randn(10, 8)}
    save_file(tensors, str(base / "model.safetensors"))
    (base / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}))
    (base / "README.md").write_text("# base model", encoding="utf-8")
    (base / "model_card.md").write_text("# base model", encoding="utf-8")
    info = export_by_shard(base, tmp_path / "out", torch.randn(8), {0: 1.0}, {0: 1.0}, "none", "llama",
                           layer_count=1)
    assert info["streamed"] is True
    assert info["base_card_left_out"] == ["README.md", "model_card.md"]
    assert publish.CARD_NAME in info["base_card_left_out"]
    assert "README.md" not in info["files_copied"] and "README.md" not in info["hashes"]
    assert not (tmp_path / "out" / "README.md").exists()


def test_the_card_carries_the_hub_metadata_the_record_names(tmp_path):
    """PR #430 review round 3: the card replaces the base's README.md, so it writes the hub fields itself."""
    import yaml

    meta = lambda m, lic: yaml.safe_load(publish.card_metadata(m, lic).split("---")[1])
    read = {"license": "apache-2.0", "written_on_card": True}
    assert meta({"model": "org/base"}, read) == {"library_name": "transformers", "license": "apache-2.0",
                                                 "base_model": "org/base"}
    # A license the run did not read and a base loaded from a local path are not written.
    local = tmp_path / "org" / "base"
    local.mkdir(parents=True)
    assert meta({"model": str(local)}, {"written_on_card": False}) == {"library_name": "transformers"}
    m = manifest(license="mit")
    write_manifest(tmp_path, m)
    card, _ = publish.build_card(tmp_path, m)
    assert card.startswith("---\n") and "license: mit" in card.split("---")[1]
