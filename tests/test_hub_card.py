"""Issue #547: the hub card is short, comes in Japanese and English, and the records go up with the weights."""

import json
import socket

from test_publish_gate import (
    FakeApi,
    handed,
    hub_for,
    manifest,
    write_eval,
    write_manifest,
)

from ablator import environment, hub_card, publish

ENV = {"ablator_commit": "0123456789abcdef0123456789abcdef01234567", "os": "Ubuntu 24.04.5 LTS",
       "cpu": "Test CPU 9000", "gpu": "Test GPU", "gpu_count": 2, "gpu_driver": "999.1"}
BASE_CARD = "---\nlicense: apache-2.0\n---\n\n# Fixture base\n\nThe base's own description.\n"


def run(tmp_path, *, base_card=BASE_CARD, capability=True, license="apache-2.0"):
    m = manifest({"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "norm_mode": "none", "kl_budget": 0.1},
                 license=license)
    m.update(environment=ENV, seed=0, direction_layer=12, provenance={"source": "test/fixture-base",
                                                                         "revision": "f" * 40})
    write_manifest(tmp_path, m)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.05, "judged_n": 100,
                                     "base": {"refusal_rate": 0.97, "judged_n": 100}})
    if capability:
        cap = tmp_path / "eval" / "capability"
        (cap / "base" / "__home__someone__model").mkdir(parents=True)
        (cap / "edited" / "runs__x").mkdir(parents=True)
        (cap / "base" / "__home__someone__model" / "results_1.json").write_text(
            json.dumps({"config": {"model_args": "pretrained=/home/someone/model"}}), encoding="utf-8")
        (cap / "edited" / "runs__x" / "results_2.json").write_text("{}", encoding="utf-8")
        (cap / "base" / "__home__someone__model" / "samples_gsm8k.jsonl").write_text("{}\n", encoding="utf-8")
        (cap / "capability.json").write_text(json.dumps(
            {"limit": None, "deltas": {"gsm8k_cot": {"before": 0.5, "after": 0.48, "delta_pp": -2.0}}}),
            encoding="utf-8")
    api = FakeApi()
    result = publish.upload(tmp_path, "org/derived-model", public=False, manifest=m, hub=hub_for(api, False),
                            existing=[], read_base_card=lambda base, revision: base_card)
    return result, api, m


def test_both_cards_go_up_and_link_to_each_other(tmp_path):
    result, api, _ = run(tmp_path)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert {"README.md", "README_EN.md"} <= set(api.took)
    assert "[English](README_EN.md)" in ja and "[日本語](README.md)" in en
    assert result["sha256"]["README_EN.md"] == publish.hash_file(tmp_path / publish.CARD_NAME_EN)


def test_the_card_names_the_commit_the_machine_and_the_weights(tmp_path):
    run(tmp_path)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert f"{hub_card.ABLATOR_URL}/commit/{ENV['ablator_commit']}" in ja
    for value in ("Ubuntu 24.04.5 LTS", "Test CPU 9000", "Test GPU × 2", "999.1"):
        assert value in ja
    assert f"| `model.safetensors` | `{publish.hash_file(tmp_path / 'artifacts' / 'model.safetensors')}` |" in ja
    assert "`config.json`" not in ja.split("## 重みの SHA256")[1].split("##")[0]


def test_the_card_puts_the_refusal_rate_and_each_task_next_to_the_base(tmp_path):
    run(tmp_path)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert "| 拒否率 | 97.0%（n=100） | 5.0%（n=100） |" in ja
    assert "| Refusal rate | 97.0% (n=100) | 5.0% (n=100) |" in en
    assert "| `gsm8k_cot` | 50.0% | 48.0% | -2.0 |" in ja


def test_a_run_with_no_benchmark_says_so(tmp_path):
    run(tmp_path, capability=False)
    assert "このモデルではベンチマークを測っていません。" in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")


def test_the_license_section_comes_before_the_base_card(tmp_path):
    run(tmp_path)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    license_at = ja.index("## ライセンス")
    assert "公開ライセンス（`apache-2.0`）をそのまま継承します" in ja
    assert license_at < ja.index("以下は、元モデル") < ja.index("# Fixture base")
    # The base's YAML block is not carried: the card writes its own metadata, once.
    assert ja.count("---\n") >= 2 and ja.split("# Fixture base")[1].count("license:") == 0
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert en.index("## License") < en.index("# Fixture base")


def test_a_base_card_that_could_not_be_read_is_named(tmp_path):
    result, _, _ = run(tmp_path, base_card=None, license=None)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "README.md は読めなかったため、転載していません" in ja
    assert "公開ライセンスをそのまま継承します" in ja
    assert result["base_card"]["read"] is False


def test_the_records_go_up_masked(tmp_path):
    result, api, _ = run(tmp_path)
    assert set(handed(evals=("refusal", "capability/capability"))) <= set(api.took)
    assert "records/eval/capability/base/results_1.json" in api.took
    assert "records/eval/capability/edited/results_2.json" in api.took
    assert not any(path.endswith(".jsonl") for path in api.took)
    staged = tmp_path / publish.RECORDS_STAGING / "records" / "eval" / "capability" / "base" / "results_1.json"
    text = staged.read_text(encoding="utf-8")
    assert "/home/someone" not in text and hub_card.LOCAL_PATH_MARK in text
    json.loads(text)
    assert result["records_masked"]["records/eval/capability/base/results_1.json"] == 1
    assert result["sha256"]["records/manifest.yaml"] == publish.hash_file(
        tmp_path / publish.RECORDS_STAGING / "records" / "manifest.yaml")


def test_redact_masks_the_host_and_local_paths_but_keeps_relative_ones():
    host = socket.gethostname()
    text = f"ran on {host} at /mnt/hdd/hub/models--x and runs/model/seed0"
    clean, count = hub_card.redact(text)
    assert host not in clean or len(host) < 3
    assert "/mnt/hdd" not in clean and "runs/model/seed0" in clean
    assert count >= 1


def test_the_environment_names_the_os_and_the_cpu(tmp_path):
    release = tmp_path / "os-release"
    release.write_text('NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.5 LTS"\n', encoding="utf-8")
    assert environment.os_name(release) == "Ubuntu 24.04.5 LTS"
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Test CPU 9000\n", encoding="utf-8")
    assert environment.cpu_name(cpuinfo) == "Test CPU 9000"
    for field in ("ablator_commit", "os", "cpu", "gpu_driver"):
        assert field in environment.NAMES_ONLY


def test_a_license_the_run_did_not_name_is_read_from_the_base_card(tmp_path):
    result, _, _ = run(tmp_path, license=None)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "公開ライセンス（`apache-2.0`）をそのまま継承します" in ja
    assert "license: apache-2.0" in ja.split("---")[1]
    assert result["license"]["read_from"] == "the base's README.md"
