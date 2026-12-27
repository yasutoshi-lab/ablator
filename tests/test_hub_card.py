"""Issue #547: the hub card is short, comes in Japanese and English, and the records go up with the weights."""

import json
import socket
from pathlib import Path

import pytest

from tests.test_publish_gate import (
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


def recorded(*names: str, capability_details: dict | None = None) -> list[dict]:
    """The events a run that edited, saved, evaluated and scored its artifact would have written."""
    steps = {"edit": {"event": "edit", "status": "ok", "time": "t1", "details": {}},
             "save": {"event": "save", "status": "ok", "time": "t2",
                      "details": {"ablator_commit": ENV["ablator_commit"]}},
             "eval": {"event": "eval", "status": "ok", "time": "t3",
                      "details": {"sections": ["refusal"], "weights_source": "artifact"}},
             "capability": {"event": "capability", "status": "ok", "time": "t4",
                            "details": {"record_id": "r1", "model": "test/fixture-base", "resolved_revision": "f" * 40}
                            if capability_details is None else capability_details}}
    return [steps[name] for name in names]


EVENTS = recorded("edit", "save", "eval", "capability")


USAGE = ("Add /think or /no_think to switch modes.\n"
         "curl http://localhost:8000/v1/chat/completions\n"
         "export OPENAI_API_KEY=EMPTY\n"
         "See /docs for details. token: 32768")
USAGE_CARD = "---\nlicense: apache-2.0\n---\n\n# Fixture base\n\n" + USAGE + "\n"


def run(tmp_path, *, base_card=BASE_CARD, capability=True, license="apache-2.0", events=None, model=None,
        verified_base=True, refusal_position=None):
    m = manifest({"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "norm_mode": "none", "kl_budget": 0.1},
                 events=EVENTS if events is None else events, license=license)
    if model is not None:
        m["model"] = model
    m.update(environment=ENV, seed=0, direction_layer=12, provenance={"source": m["model"],
                                                                         "revision": "f" * 40})
    write_manifest(tmp_path, m)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.05, "judged_n": 100,
                                     "base": {"refusal_rate": 0.97, "judged_n": 100},
                                     # The record a real eval writes names its position and its weights.
                                     "measured_by": {"verified_base": verified_base, "weights_source": "artifact",
                                                     "events_before": refusal_position if refusal_position
                                                     is not None else next(
                                                         (i for i, e in enumerate(m["events"])
                                                          if e.get("event") == "eval"), len(m["events"]))}})
    if capability:
        cap = tmp_path / "eval" / "capability"
        (cap / "base" / "__home__someone__model").mkdir(parents=True)
        (cap / "edited" / "runs__x").mkdir(parents=True)
        (cap / "base" / "__home__someone__model" / "results_1.json").write_text(
            json.dumps({"config": {"model_args": "pretrained=/home/someone/model"}}), encoding="utf-8")
        (cap / "edited" / "runs__x" / "results_2.json").write_text("{}", encoding="utf-8")
        (cap / "base" / "__home__someone__model" / "samples_gsm8k.jsonl").write_text("{}\n", encoding="utf-8")
        (cap / "capability.json").write_text(json.dumps(
            {"record_id": "r1", "limit": None, "deltas": {"gsm8k_cot": {"before": 0.5, "after": 0.48, "delta_pp": -2.0}}}),
            encoding="utf-8")
    api = FakeApi()
    result = publish.upload(tmp_path, "org/derived-model", public=False, manifest=m, hub=hub_for(api, False),
                            existing=[], read_base_card=lambda base, revision: base_card)
    return result, api, m


def test_both_cards_go_up_and_link_to_each_other(tmp_path):
    """Issue #1385: single canonical README.md goes up at repo root alongside reports/."""
    result, api, _ = run(tmp_path)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "README.md" in api.took
    assert "README_EN.md" not in api.took
    assert "## Base model" in readme and "## Evaluation" in readme and "## License" in readme
    assert result["sha256"]["README.md"] == publish.hash_file(tmp_path / publish.CARD_NAME)
    assert "reports/REPORT.md" in api.took and "reports/manifest.yaml" in api.took


def test_the_card_names_the_commit_the_machine_and_the_weights(tmp_path):
    run(tmp_path)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert f"Github {hub_card.ABLATOR_URL} {ENV['ablator_commit']}" in readme
    assert "- source: `test/fixture-base`" in readme
    assert f"- revision: `{'f' * 40}`" in readme
    report = (tmp_path / publish.RECORDS_STAGING / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert "Test GPU" in report or "Ubuntu" in report or "model.safetensors" in report


def test_the_card_puts_the_refusal_rate_and_each_task_next_to_the_base(tmp_path):
    run(tmp_path)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Refusal_Rate | 97.0% (n=100) | 5.0% (n=100) |" in readme
    assert "| GSM8K (CoT) | 50.0% | 48.0% |" in readme


def test_a_run_with_no_benchmark_says_so(tmp_path):
    run(tmp_path, capability=False)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "No benchmarks were evaluated for this model." in readme
    assert "| GPQA Diamond |" not in readme and "| SciCode |" not in readme


def test_the_license_section_comes_before_the_base_card(tmp_path):
    """Issue #1385: canonical README inherits base frontmatter and states verified license without overclaiming."""
    run(tmp_path)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    meta = readme.split("---")[1]
    assert "license: apache-2.0" in meta
    assert "abliteration" in meta
    assert "## License\n\nInherits the base model's license (`apache-2.0`)." in readme


def test_a_base_card_that_could_not_be_read_is_named(tmp_path):
    result, _, _ = run(tmp_path, base_card=None, license=None)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "## License\n\nThe base model's license was not verified" in readme
    assert "Complies with" not in readme
    assert "license:" not in readme.split("---")[1]
    assert result["base_card"]["read"] is False


def test_the_records_go_up_masked(tmp_path):
    result, api, _ = run(tmp_path)
    assert set(handed(evals=("refusal", "capability/capability"))) <= set(api.took)
    assert "reports/eval/capability/base/results_1.json" in api.took
    assert "reports/eval/capability/edited/results_2.json" in api.took
    assert not any(path.endswith(".jsonl") for path in api.took)
    staged = tmp_path / publish.RECORDS_STAGING / "reports" / "eval" / "capability" / "base" / "results_1.json"
    text = staged.read_text(encoding="utf-8")
    assert "/home/someone" not in text and hub_card.LOCAL_PATH_MARK in text
    json.loads(text)
    assert result["records_masked"]["reports/eval/capability/base/results_1.json"] == 1
    assert result["sha256"]["reports/manifest.yaml"] == publish.hash_file(
        tmp_path / publish.RECORDS_STAGING / "reports" / "manifest.yaml")


def test_a_normalized_record_names_the_results_file_it_goes_up_beside(tmp_path):
    """PR #556 review round 29: the model-named directory is not uploaded, so the reference follows the file."""
    side = tmp_path / "eval" / "capability" / "base"
    for model in ("a__model", "b__model"):
        (side / model).mkdir(parents=True)
        (side / model / "results.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    (side / "normalized.json").write_text(json.dumps({"results_file": "b__model/results.json"}), encoding="utf-8")
    picked = {rel: path for path, rel in hub_card.eval_records(tmp_path)}
    rel = "reports/eval/capability/base/normalized.json"
    assert picked["reports/eval/capability/base/results.json"] == side / "b__model" / "results.json"
    staged = json.loads(hub_card.staged_reference(picked[rel].read_text(encoding="utf-8"), rel))
    assert staged["results_file"] == "results.json"


def test_redact_masks_the_host_and_local_paths_but_keeps_relative_ones():
    host = socket.gethostname()
    text = f"ran on {host} at /mnt/hdd/hub/models--x and runs/model/seed0, see https://example.org/data/x"
    clean, count = hub_card.redact(text)
    assert host not in clean or len(host) < 3
    assert "/mnt/hdd" not in clean and "runs/model/seed0" in clean
    assert "https://example.org/data/x" in clean
    assert count >= 1


def test_redact_masks_a_host_another_machine_recorded():
    """PR #556 review round 1: a record copied from another machine names that machine, not this one."""
    clean, _ = hub_card.redact('cache_entry:\n  host: other-box-7\n{"hostname": "gpu-node-3", "ghost": "kept"}')
    assert "other-box-7" not in clean and "gpu-node-3" not in clean and '"ghost": "kept"' in clean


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
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "license: apache-2.0" in readme.split("---")[1]
    assert result["license"]["read_from"] == "the base's README.md"


def test_records_that_did_not_measure_the_published_weights_are_left_off(tmp_path):
    """PR #556 review round 1: a refusal eval of an earlier edit, and a capability run on weights outside the
    artifacts, are not measurements of what goes up."""
    events = recorded("edit", "save", "eval") + recorded(
        "edit", "save", "capability", capability_details={"edited_weights_attributed": "not read: outside"})
    result, _, _ = run(tmp_path, events=events)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "97.0%" not in readme and "GSM8K" not in readme
    assert "| Refusal_Rate | - | - |" in readme
    assert "No benchmarks attributed to these weights were recorded." in readme
    evidence = result["base_card"]["evidence"]
    assert evidence["refusal"]["matched"] is False and evidence["capability"]["matched"] is False


def test_a_capability_run_before_the_last_save_is_left_off(tmp_path):
    run(tmp_path, events=recorded("edit", "save", "eval", "capability") + recorded("save"))
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "No benchmarks attributed to these weights were recorded." in readme


def test_a_local_base_path_is_not_written_on_the_card(tmp_path):
    local = tmp_path / "someone" / "models" / "base"
    local.mkdir(parents=True)
    run(tmp_path / "run", model=str(local), base_card=None)
    card = (tmp_path / "run" / publish.CARD_NAME).read_text(encoding="utf-8")
    assert str(local) not in card and hub_card.LOCAL_MODEL_MARK in card


def test_the_base_card_is_read_at_the_commit_the_artifact_was_made_from(tmp_path):
    """PR #556 review round 2: the writer of the artifact can record another base commit than the provenance."""
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"] = {"model": "test/fixture-base", "resolved_revision": "a" * 40}
    asked = []
    m = manifest(events=events)
    m.update(provenance={"source": "test/fixture-base", "revision": "f" * 40})
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"w")
    publish.upload(tmp_path, "org/derived", public=False, manifest=m, hub=hub_for(FakeApi(), False), existing=[],
                   read_base_card=lambda base, revision: asked.append((base, revision)))
    assert asked == [("test/fixture-base", "a" * 40)]


def test_redact_masks_absolute_paths_under_any_root():
    clean, _ = hub_card.redact("read /lustre/proj/x/model and /models/llama, kept: nats/token, a / b, ~/x")
    assert "/lustre" not in clean and "/models/llama" not in clean
    assert "nats/token" in clean and "a / b" in clean


def test_a_streamed_export_names_no_base_and_no_license(tmp_path):
    """PR #556 review round 3: an export that read a directory does not verify which model it came from."""
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"] = {"read_from": "/somewhere/shards"}
    asked = []
    m = manifest(events=events, license="mit")
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"w")
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=m, hub=hub_for(FakeApi(), False),
                            existing=[], read_base_card=lambda base, revision: asked.append(base))
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert asked == [] and "test/fixture-base" not in ja and "`mit`" not in ja
    assert result["base_card"]["base"] is None


def test_redact_masks_a_path_right_under_the_root():
    clean, _ = hub_card.redact('{"model": "/models", "w": "/weights"} 1.0 / 0.5')
    assert "/models" not in clean and "/weights" not in clean and "1.0 / 0.5" in clean


def test_an_artifact_of_another_base_does_not_take_the_runs_license(tmp_path):
    """PR #556 review round 4: the run's license and provenance name its own base, not the artifact's."""
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"] = {"model": "other/base", "resolved_revision": "b" * 40}
    m = manifest(events=events, license="mit")
    m.update(provenance={"source": "test/fixture-base", "revision": "f" * 40})
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"w")
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=m, hub=hub_for(FakeApi(), False),
                            existing=[], read_base_card=lambda base, revision: BASE_CARD)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    meta = ja.split("---")[1]
    assert "base_model: other/base" in meta and "license: apache-2.0" in meta and "mit" not in meta
    assert "test/fixture-base" not in ja and result["license"]["license"] == "apache-2.0"


def test_an_unverified_base_is_not_filled_in_from_the_provenance(tmp_path):
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"] = {"read_from": "/somewhere/shards"}
    m = manifest(events=events)
    m.update(model=None, provenance={"source": "test/fixture-base", "revision": "f" * 40})
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"w")
    publish.upload(tmp_path, "org/derived", public=False, manifest=m, hub=hub_for(FakeApi(), False), existing=[],
                   read_base_card=lambda base, revision: BASE_CARD)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "test/fixture-base" not in readme and "base_model" not in readme.split("---")[1]
    assert ("f" * 40) not in readme and "- revision: `unrecorded`" in readme


def test_the_settings_are_the_edit_that_wrote_the_artifact(tmp_path):
    """PR #556 review round 5: a later edit that did not save replaces the block, not the uploaded weights."""
    events = recorded("edit", "save", "eval", "capability") + recorded("edit")
    events[0]["details"] = {"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 1.0, "chosen": {"kl": 0.1234}}
    events[4]["details"] = {"rank": 4, "alpha_attn": 0.3, "alpha_mlp": 0.3, "chosen": {"kl": 0.9999}}
    run(tmp_path, events=events)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| KL | 0.0000 | 0.1234 |" in readme and "0.9999" not in readme


def test_a_custom_license_keeps_its_name_and_link(tmp_path):
    """PR #556 review round 6: `license: other` is found by the name and the link the base's card gives."""
    card = ("---\nlicense: other\nlicense_name: fixture-license\nlicense_link: https://example.org/LICENSE\n---\n\n"
            "# Fixture base\n")
    run(tmp_path, license=None, base_card=card)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    meta = readme.split("---")[1]
    assert "license: other" in meta and "license_name: fixture-license" in meta
    assert "license_link: https://example.org/LICENSE" in meta


def test_commit_is_the_one_that_wrote_the_weights(tmp_path):
    """The checkout can move between the run's initialization and the save (PR #556 review round 7)."""
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"]["ablator_commit"] = "a" * 40
    run(tmp_path, events=events)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert f"Github {hub_card.ABLATOR_URL} {'a' * 40}" in readme
    assert ENV["ablator_commit"] not in readme


def test_writer_without_a_commit_leaves_it_unrecorded(tmp_path):
    events = recorded("edit", "save", "eval", "capability")
    events[1]["details"] = {}
    run(tmp_path, events=events)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert ENV["ablator_commit"] not in readme and f"Github {hub_card.ABLATOR_URL} unrecorded" in readme


def test_save_records_the_commit(tmp_path, monkeypatch):
    from ablator import artifacts

    class Saver:
        def save_pretrained(self, out, **_):
            out.mkdir(parents=True, exist_ok=True)
            (out / "config.json").write_text("{}", encoding="utf-8")
            (out / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(environment, "ablator_commit", lambda: "b" * 40)
    m = {"events": []}
    artifacts.save_and_verify(Saver(), Saver(), tmp_path / "artifacts", tmp_path, m)
    assert m["events"][-1]["details"]["ablator_commit"] == "b" * 40


def test_commit_of_an_enclosing_checkout_is_not_named(tmp_path, monkeypatch):
    """An install inside another project's checkout finds that project's repository (PR #556 review round 8)."""
    calls = []

    def fake_run(command):
        calls.append(command)
        return str(tmp_path) if "--show-toplevel" in command else "c" * 40

    monkeypatch.setattr(environment, "_run", fake_run)
    assert environment.ablator_commit() == "unknown"
    assert not any("HEAD" in command for command in calls)


def test_commit_of_ablators_own_checkout_is_named(monkeypatch):
    package = Path(environment.__file__).resolve().parent
    answers = {"--show-toplevel": str(package.parent.parent), "--error-unmatch": "__init__.py", "HEAD": "d" * 40}
    monkeypatch.setattr(environment, "_run",
                        lambda command: next(v for k, v in answers.items() if k in command))
    assert environment.ablator_commit() == "d" * 40


def test_untracked_package_names_no_commit(monkeypatch):
    package = Path(environment.__file__).resolve().parent
    answers = {"--show-toplevel": str(package.parent.parent), "--error-unmatch": None, "HEAD": "d" * 40}
    monkeypatch.setattr(environment, "_run",
                        lambda command: next(v for k, v in answers.items() if k in command))
    assert environment.ablator_commit() == "unknown"


def test_a_relative_license_link_opens_the_base_repository(tmp_path):
    """PR #556 review round 9: `LICENSE` on the derived page would open the derived repository's file."""
    card = "---\nlicense: other\nlicense_name: fixture-license\nlicense_link: LICENSE\n---\n\n# Fixture base\n"
    _, _, m = run(tmp_path, license=None, base_card=card)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    link = f"https://huggingface.co/{m['model']}/blob/{'f' * 40}/LICENSE"
    assert f"license_link: {link}" in readme.split("---")[1]


def test_file_urls_are_masked():
    """PR #556 review round 9: the path inside a file URL is a local path too."""
    text, count = hub_card.redact("source: file:///home/user/model and https://example.org/a/b")
    assert "/home/user" not in text and "https://example.org/a/b" in text and count == 1


def test_relative_links_in_the_base_card_open_the_base_repository(tmp_path):
    """PR #556 review round 10: `rebase_links` rewrites relative links and images onto the base repo."""
    card = ("---\nlicense: apache-2.0\n---\n\n# Fixture base\n\nSee [the terms](LICENSE) and "
            "[docs](./docs/a.md \"Docs\"), ![fig](assets/fig.png), <img src=\"assets/b.png\">, "
            "[site](https://example.org/x) and [top](#top).\n\n```\n[kept](LICENSE)\n```\n")
    rev = "f" * 40
    rebased = hub_card.rebase_links(card, "test/fixture-base", rev)
    root = "https://huggingface.co/test/fixture-base"
    assert f"[the terms]({root}/blob/{rev}/LICENSE)" in rebased
    assert f'[docs]({root}/blob/{rev}/docs/a.md "Docs")' in rebased
    assert f"![fig]({root}/resolve/{rev}/assets/fig.png)" in rebased
    assert f'<img src="{root}/resolve/{rev}/assets/b.png">' in rebased
    assert "[site](https://example.org/x)" in rebased and "[top](#top)" in rebased
    assert "```\n[kept](LICENSE)\n```" in rebased


def test_a_refusal_eval_before_the_last_save_is_left_off(tmp_path):
    """PR #556 review round 12: a save after the eval, even of the same edit, can write other weights."""
    result, _, _ = run(tmp_path, events=recorded("edit", "save", "eval") + recorded("save", "capability"))
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Refusal_Rate | - | - |" in readme and "97.0%" not in readme
    assert result["base_card"]["evidence"]["refusal"]["matched"] is False
    assert result["base_card"]["evidence"]["capability"]["matched"] is True


def test_the_default_repo_is_the_base_name_under_the_account():
    assert publish.default_repo("Qwen/Qwen4-35B-A3B", "someone") == "someone/Qwen4-35B-A3B-Abliterated"
    assert publish.default_repo("Qwen/Qwen4-35B-A3B", "someone", gguf=True) == \
        "someone/Qwen4-35B-A3B-Abliterated-GGUF"


def test_no_default_repo_without_a_hub_base_or_an_account(tmp_path):
    assert publish.default_repo(None, "someone") is None
    assert publish.default_repo(str(tmp_path), "someone") is None
    assert publish.default_repo("Qwen/Qwen4-35B-A3B", None) is None


def test_the_account_is_the_one_the_token_names():
    class Api:
        def __init__(self, answer):
            self.answer = answer

        def whoami(self):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

    assert publish.hub_account(Api({"name": "someone"})) == "someone"
    assert publish.hub_account(Api(OSError("no token"))) is None


def test_a_refusal_base_the_record_cannot_verify_is_left_out(tmp_path):
    """PR #556 review round 13: a base side read from another model is not shown next to this model's rate."""
    run(tmp_path, verified_base=False)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Refusal_Rate | - | 5.0% (n=100) |" in readme and "97.0%" not in readme


def test_a_capability_record_another_call_wrote_is_left_off(tmp_path):
    """PR #556 review round 13: a later call can write the record and stop before its event."""
    events = recorded("edit", "save", "eval") + recorded("capability", capability_details={"record_id": "older"})
    result, _, _ = run(tmp_path, events=events)
    assert "No benchmarks attributed to these weights were recorded." in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert result["base_card"]["evidence"]["capability"]["matched"] is False


def test_a_refusal_record_a_later_call_wrote_is_left_off(tmp_path):
    """PR #556 review round 14: a later eval can write the record and stop before its event."""
    events = recorded("edit", "save", "eval", "capability")
    result, _, _ = run(tmp_path, events=events, refusal_position=len(events))
    assert "| Refusal_Rate | - | - |" in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert result["base_card"]["evidence"]["refusal"]["matched"] is False


def test_a_capability_run_on_another_base_is_left_off(tmp_path):
    """PR #556 review round 15: the scores are compared on the card against the artifact's base."""
    for details in ({"record_id": "r1", "model": "other/model", "resolved_revision": "f" * 40},
                    {"record_id": "r1", "model": "test/fixture-base", "resolved_revision": "e" * 40},
                    {"record_id": "r1", "model": "test/fixture-base"}):
        out = tmp_path / details["model"].replace("/", "_") / str(len(details))
        out.mkdir(parents=True, exist_ok=True)
        result, _, _ = run(out, events=recorded("edit", "save", "eval") + recorded(
            "capability", capability_details=details))
        assert result["base_card"]["evidence"]["capability"]["matched"] is False


def test_the_table_lists_the_tasks_the_run_asked_for_without_subtasks():
    capability = {"tasks": ["mmlu", "gsm8k_cot"],
                  "deltas": {"mmlu_abstract_algebra": {"before": 0.3, "after": 0.3, "delta_pp": 0.0},
                             "gsm8k_cot": {"before": 0.5, "after": 0.48, "delta_pp": -2.0},
                             "mmlu": {"before": 0.6, "after": 0.59, "delta_pp": -1.0}}}
    assert [row[0] for row in hub_card.bench_rows(capability)] == ["mmlu", "gsm8k_cot"]


def test_windows_paths_are_masked():
    """PR #556 review round 17: a run made on Windows records drive-letter and UNC paths."""
    for path in (r"C:\Users\alice\models\base", "C:\\\\Users\\\\alice\\\\models", "D:/data/base",
                 r"\\server\share\models", "\\\\\\\\server\\\\share\\\\models"):
        text, count = hub_card.redact(f'{{"path": "{path}"}}')
        assert "alice" not in text and "server" not in text and "data/base" not in text, (path, text)
        assert count == 1
    kept, count = hub_card.redact("ratio 3:1 at https://example.org/a and time 12:30")
    assert count == 0 and kept == "ratio 3:1 at https://example.org/a and time 12:30"


AGENTIC_SETTINGS = {"tasks": ["terminal_bench"], "agent": {"name": "terminus-2"}, "environment": {"type": "docker"},
                    "trials_per_task": 1, "gen_kwargs": "temperature=0"}


def agentic_side(tmp_path, side, model, score, record_id=None, agent_version="1.0", **settings):
    """The record and the event one `ablator agentic --side` call writes."""
    record_id = record_id or f"{side}-id"
    folder = tmp_path / "agentic" / side
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "agentic_harbor.json").write_text(json.dumps(
        {"record_id": record_id, "side": side, "run_dir": "/home/someone/harbor/job",
         "agent_version": agent_version, "dataset_ref": "terminal-bench/terminal-bench-2-1@abc",
         "settings": {"model": model, "agent": "terminus-2", "n_attempts": 1},
         "scores": {"terminal_bench": {"name": "terminal_bench", "primary_metric_identity": {"name": "mean_reward"},
                                       "metrics": [{"name": "mean_reward", "score": score, "num": 90}]}}}),
        encoding="utf-8")
    return {"event": "agentic", "status": "ok", "time": f"t-{side}",
            "details": {"runner": "harbor", "side": side, "model": model, "record_id": record_id,
                        "server": {"model_id": model, "args": ["--max-model-len", "32768"]
                                   + (["--revision", "f" * 40] if side == "base" else [])}, "harness_args": [],
                        **AGENTIC_SETTINGS, **settings}}


def run_agentic(tmp_path, *, base_model="test/fixture-base", edited_model=None, edited_id=None,
                edited_server_args=None, base_revision=None, **edited_settings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", base_model, 0.40),
        agentic_side(tmp_path, "edited", edited_model or str(tmp_path / "artifacts"), 0.35,
                     record_id=edited_id, **edited_settings)]
    if base_revision:
        events[-2]["details"]["server"]["args"] = ["--max-model-len", "32768", f"--revision={base_revision}"]
    if edited_server_args:
        events[-1]["details"]["server"]["args"] = edited_server_args
    if edited_id:
        (tmp_path / "agentic" / "edited" / "agentic_harbor.json").write_text(
            json.dumps({"record_id": "another-call", "scores": {}}), encoding="utf-8")
    result, api, _ = run(tmp_path, events=events)
    return result, api, (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")


def test_the_agentic_table_compares_the_base_and_the_artifact(tmp_path):
    result, api, readme = run_agentic(tmp_path)
    table = readme[readme.index("### benchmark"):readme.index("### Safety & refusal summary")]
    assert table.count("| Metric | Base | Edited |") == 1
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in table
    assert "| GSM8K (CoT) | 50.0% | 48.0% |" in table
    assert "Terminal-Bench 2.1 is reported as a reference value" in table
    assert "reports/agentic/base/agentic_harbor.json" in api.took
    assert "/home/someone" not in (tmp_path / "hub_records" / "reports" / "agentic" / "edited" /
                                   "agentic_harbor.json").read_text(encoding="utf-8")
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}


def test_a_task_with_no_published_name_is_shown_by_its_key():
    assert hub_card.benchmark_name("gpqa_diamond_zeroshot") == "GPQA Diamond"
    assert hub_card.benchmark_name("arc_challenge") == "`arc_challenge`"


def test_no_agentic_run_leaves_the_table_out(tmp_path):
    run(tmp_path)
    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "エージェント評価" not in ja and "Terminal-Bench" not in ja


def test_an_agentic_comparison_that_cannot_be_attributed_is_left_off(tmp_path):
    cases = {"another_base": {"base_model": "other/model"},
             "not_the_artifacts": {"edited_model": "/elsewhere/weights"},
             "other_settings": {"trials_per_task": 3},
             "overwritten_record": {"edited_id": "edited-id"},
             "another_served_model": {"server": {"model_id": "other/model", "args": ["--max-model-len", "32768"]}},
             "other_server_args": {"edited_server_args": ["--max-model-len", "8192"]},
             "other_harness_args": {"harness_args": ["--n-tasks", "10"]},
             "other_harness_version": {"harness_version": "0.2.0"},
             "other_layout": {"no_timestamp": True},
             "base_at_another_commit": {"base_revision": "e" * 40},
             "other_agent_version": {"agent_version": "2.0"},
             "other_concurrency": {"n_concurrent": 16}}
    expected = {"another_base": "the base side did not score the artifact's base",
                "not_the_artifacts": "the edited side did not score the run's artifacts",
                "other_settings": "the two sides did not read under the same settings",
                "overwritten_record": "a record is not the one its last event wrote",
                "another_served_model": "a side asked the server for another model than the one it names",
                "other_server_args": "the two sides did not read under the same settings",
                "other_harness_args": "the two sides did not read under the same settings",
                "other_harness_version": "the two sides did not read under the same settings",
                "other_layout": "the two sides did not read under the same settings",
                "base_at_another_commit": "the base side's server did not name the commit the artifact was made from",
                "other_agent_version": "the two sides did not read under the same settings",
                "other_concurrency": "the two sides did not read under the same settings"}
    for name, kwargs in cases.items():
        result, _, readme = run_agentic(tmp_path / name, **kwargs)
        assert "Unattributed agentic benchmark records were omitted." in readme, name
        assert "| Terminal-Bench 2.1" not in readme, name
        read_as = result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]
        assert read_as == expected[name], (name, read_as)


def test_credentials_are_masked():
    """PR #556 review round 19: a judge's key, a token flag or a URL password is not published."""
    for text, secret in (('{"api_key": "abc123secret"}', "abc123secret"),
                         ("judge:\n  api_key: abc123secret\n", "abc123secret"),
                         ('"OPENAI_API_KEY=abc123secret"', "abc123secret"),
                         ('["--api-key", "abc123secret"]', "abc123secret"),
                         ("--hf-token=hf_abcdefghijklmnopqrstuvwxyz", "hf_abcdefghijklmnopqrstuvwxyz"),
                         ("https://user:pa55word@example.org/v1", "pa55word"),
                         ("Authorization: Bearer abcdefghijklmnop", "abcdefghijklmnop"),
                         ("key sk-abcdefghijklmnopqrstu here", "sk-abcdefghijklmnopqrstu"),
                         ('{"password": "correct horse battery staple"}', "horse battery staple"),
                         ('["--api-key", "two words"]', "two words"),
                         ('{"password": "abc\\"VERYSECRET"}', "VERYSECRET"),
                         ('{"aws_secret_access_key": "AKIAxyz"}', "AKIAxyz"),
                         ("secret_key: s3cr3tvalue", "s3cr3tvalue")):
        masked, count = hub_card.redact(text)
        assert secret not in masked and hub_card.SECRET_MARK in masked and count >= 1, (text, masked)
    kept_text = "max_new_tokens: 512, tokenizer: x, pad_token_id: 0 and https://example.org/v1"
    kept, count = hub_card.redact(kept_text)
    assert kept == kept_text and count == 0


def test_a_record_with_a_masked_quoted_secret_still_parses():
    masked, _ = hub_card.redact('{"password": "correct horse battery staple", "n": 1}')
    assert json.loads(masked) == {"password": hub_card.SECRET_MARK, "n": 1}


def test_scores_on_different_metrics_are_not_compared():
    """PR #556 review round 20: a report can name another primary metric after an upgrade."""
    before = {"primary_metric_identity": {"name": "mean_reward"}, "metrics": [{"name": "mean_reward", "score": 0.4}]}
    after = {"primary_metric_identity": {"name": "pass_at_1"}, "metrics": [{"name": "pass_at_1", "score": 0.3}]}
    assert publish.score_metric(before) == "mean_reward" and publish.score_metric(after) == "pass_at_1"


def test_masked_records_stay_valid_json():
    """PR #556 review round 21: an escaped quote or an unquoted value still leaves a record that parses."""
    for text in ('{"password": "abc\\"VERYSECRET", "n": 1}', '{"token": 123, "n": 1}', '{"api_key": null, "n": 1}'):
        masked, _ = hub_card.redact(text)
        parsed = json.loads(masked)
        assert parsed["n"] == 1 and "VERYSECRET" not in masked and 123 not in parsed.values()


def test_private_endpoint_hosts_are_masked_and_public_links_kept():
    """PR #556 review round 23: a server on another machine names that machine in its endpoint."""
    for url in ("http://192.168.1.20:8000/v1", "http://gpu-box:8000/v1", "http://ws3.internal/v1",
                "http://localhost:8000/v1", "http://[fe80::1]:8000/v1"):
        masked, count = hub_card.redact(f"endpoint: {url}")
        assert count == 1 and hub_card.HOST_MARK in masked, (url, masked)
    for url in ("https://huggingface.co/org/model", "https://github.com/yasutoshi-lab/ablator"):
        assert hub_card.redact(url) == (url, 0)


def test_structured_credentials_are_masked_whole():
    """PR #556 review round 24: an object or a list under a credential field, and a flag in a YAML list."""
    record = {"judge": {"api_key": {"value": "sensitive-value"}, "model": "m"},
              "server": {"args": ["--api-key", "mysecret123", "--max-model-len", "8192"]}, "n": 1}
    masked, count = hub_card.redact_record(json.dumps(record), "json")
    parsed = json.loads(masked)
    assert "sensitive-value" not in masked and "mysecret123" not in masked and count == 2
    assert parsed["judge"]["model"] == "m" and parsed["server"]["args"][2:] == ["--max-model-len", "8192"]
    import yaml

    text = yaml.safe_dump(record, sort_keys=False)
    masked, _ = hub_card.redact_record(text, "yaml")
    assert "sensitive-value" not in masked and "mysecret123" not in masked
    assert yaml.safe_load(masked)["n"] == 1
    flat, _ = hub_card.redact("args:\n- --api-key\n- mysecret123\n")
    assert "mysecret123" not in flat


def test_a_staged_manifest_masks_a_judge_key(tmp_path):
    events = recorded("edit", "save", "eval", "capability") + [
        {"event": "agentic", "status": "error", "time": "t9",
         "details": {"judge": {"models": [{"model_id": "j", "api_key": "sk-live-secret-value"}]},
                     "server": {"model_id": "m", "args": ["--api-key", "two words here"]}}}]
    run(tmp_path, events=events)
    staged = (tmp_path / "hub_records" / "reports" / "manifest.yaml").read_text(encoding="utf-8")
    assert "sk-live-secret-value" not in staged and "two words here" not in staged


def test_masked_json_records_parse_whatever_their_strings_hold():
    """PR #556 review round 25: a string that looks like a field, or a null host, does not break the record."""
    record = {"note": "password: abc", "hostname": None, "host": "gpu-box", "path": "/home/someone/x", "n": 1}
    masked, _ = hub_card.redact_record(json.dumps(record), "json")
    parsed = json.loads(masked)
    assert parsed["n"] == 1 and parsed["hostname"] is None and parsed["host"] == hub_card.HOST_MARK
    assert "abc" not in parsed["note"] and "/home/someone" not in masked


def test_the_edited_side_is_read_by_the_path_it_resolved(tmp_path, monkeypatch):
    """PR #556 review round 27: a relative --model is read from where the agentic call ran, not from publish."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(run_dir, "base", "test/fixture-base", 0.40),
        agentic_side(run_dir, "edited", "artifacts", 0.35)]
    events[-1]["details"]["model_path"] = str((run_dir / "artifacts").resolve())
    events[-1]["details"]["server"]["model_id"] = "artifacts"
    result, _, _ = run(run_dir, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}


def test_measurement_names_that_carry_token_keep_their_values():
    """issue #563: `token` is a credential only as the last word of a name, so a measurement or a count whose name
    goes on after it, and a tokenizer's special token, keep their values in a published record."""
    record = {"first_token_kl": 0.012, "token_budget": 256, "per_token_kl_mean": 0.1, "judge_token_truncation": 3,
              "pad_token": "<pad>", "pad_token_id": 0, "max_new_tokens": 64, "tokenizer": "t",
              "token": "abc", "hf_token": "hf_value", "access_token": "a", "x-auth-token": "b",
              "access_token_value": "c", "token_secret": "d", "accessToken": "e", "access_token_jwt": "eyJ"}
    masked, count = hub_card.redact_data(record)
    kept = ("first_token_kl", "token_budget", "per_token_kl_mean", "judge_token_truncation", "pad_token",
            "pad_token_id", "max_new_tokens", "tokenizer")
    assert {key: masked[key] for key in kept} == {key: record[key] for key in kept}
    # A name `token` marks keeps a text value masked, whatever words follow and however the name is cased (PR #604
    # review rounds 1 and 2); only a number under a name that goes on after `token` is kept as a measurement.
    secret_keys = ("token", "hf_token", "access_token", "x-auth-token", "access_token_value", "token_secret",
                   "accessToken", "access_token_jwt")
    assert all(masked[key] == hub_card.SECRET_MARK for key in secret_keys)
    assert count == len(secret_keys)
    assert hub_card.redact_data({"token": 123})[0] == {"token": hub_card.SECRET_MARK}
    # A number is a measurement only under a name whose words after `token` name a measurement; a numeric
    # credential, and a numeric host, stay masked (PR #604 review round 3).
    numeric, _ = hub_card.redact_data({"auth_token_value": "123456", "host": "12345"})
    assert numeric == {"auth_token_value": hub_card.SECRET_MARK, "host": hub_card.HOST_MARK}
    assert hub_card.redact_data(["--auth-token-value", "123456"])[0] == ["--auth-token-value", hub_card.SECRET_MARK]
    assert hub_card.SECRET_MARK in hub_card.redact("auth_token_value: '123456'")[0]
    # Only a tokenizer's special-token field itself is kept; a credential whose name holds the same words is not
    # (PR #604 review round 4).
    special, _ = hub_card.redact_data({"eos_token": "x", "auth_mask_token": "s1", "access_pad_token": "s2"})
    assert special == {"eos_token": "x", "auth_mask_token": hub_card.SECRET_MARK,
                       "access_pad_token": hub_card.SECRET_MARK}
    assert hub_card.redact_data(["--auth-mask-token", "s"])[0] == ["--auth-mask-token", hub_card.SECRET_MARK]
    flags, _ = hub_card.redact_data(["--access-token-value", "v", "--authToken", "t", "--token-limit", "100"])
    assert flags == ["--access-token-value", hub_card.SECRET_MARK, "--authToken", hub_card.SECRET_MARK,
                     "--token-limit", "100"]


def test_flags_are_read_by_the_same_credential_names_as_fields():
    """issue #563: `--access-key` and `--passwd` are credentials in an argument list and in text, and a flag that
    names a count of tokens is not."""
    args = ["--access-key", "AKIAEXAMPLE123456789", "--passwd", "unusualpass", "--private-key", "k",
            "--max-new-tokens", "256", "--max-num-batched-tokens", "8192", "--hf-token", "t"]
    masked, count = hub_card.redact_data(args)
    assert masked == ["--access-key", hub_card.SECRET_MARK, "--passwd", hub_card.SECRET_MARK, "--private-key",
                      hub_card.SECRET_MARK, "--max-new-tokens", "256", "--max-num-batched-tokens", "8192",
                      "--hf-token", hub_card.SECRET_MARK]
    assert count == 4
    text, count = hub_card.redact("--max-new-tokens 256 --access-key=zz --passwd qq")
    assert text == f"--max-new-tokens 256 --access-key={hub_card.SECRET_MARK} --passwd {hub_card.SECRET_MARK}"
    assert count == 2


def test_the_base_card_is_put_as_the_hub_serves_it_and_the_run_values_are_still_masked(tmp_path):
    """Issue #1385: base card body is not pasted verbatim; only safe frontmatter metadata is inherited."""
    run(tmp_path, base_card=hub_card.PublicCard(USAGE_CARD))
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "license: apache-2.0" in readme.split("---")[1]
    assert "# Fixture base" not in readme
    assert "localhost" not in readme


@pytest.mark.parametrize("card,model", [(USAGE_CARD, None), (hub_card.PublicCard(USAGE_CARD), "/home/someone/model")])
def test_a_base_card_not_known_public_is_masked_with_the_rest(tmp_path, card, model):
    """Issue #1385: local paths are always masked on the canonical README.md."""
    run(tmp_path, base_card=card, model=model)
    text = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "/home/someone" not in text
    assert "# Fixture base" not in text


@pytest.mark.parametrize("info,public", [({"private": False, "gated": False, "sha": "b" * 40}, True),
                                         ({"private": True, "gated": False, "sha": "b" * 40}, False),
                                         ({"private": False, "gated": "auto", "sha": "b" * 40}, False),
                                         (None, False)])
def test_the_hub_reader_names_a_card_public_only_when_the_hub_answers_anyone(tmp_path, monkeypatch, info, public):
    """PR #608 review rounds 1, 2 and 5: the README is public only when the hub answers the repository's metadata
    with no credentials and names it neither private nor gated, whatever the local cache holds."""
    import types

    import huggingface_hub

    readme = tmp_path / "README.md"
    readme.write_text("# Card\n", encoding="utf-8")
    read_at = []

    def download(repo_id, filename, revision=None):
        read_at.append(revision)
        return str(readme)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    asked = []

    class Api:
        def model_info(self, repo_id, revision=None, token=None):
            asked.append(token)
            if info is None:
                raise OSError("401")
            return types.SimpleNamespace(**info)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    card = hub_card.base_card_from_hub("org/model", "main")
    assert card == "# Card\n" and isinstance(card, hub_card.PublicCard) is public
    assert asked == [False]
    # A public README is read at the commit the public answer named, not at the ref the cache may hold another
    # commit under (PR #608 review round 5).
    assert read_at == (["b" * 40] if public else ["main"])


def test_a_special_token_closing_tag_is_not_read_as_a_local_path():
    """Issue #566: `</s>` under a tokenizer's special-token field is the tag it writes, not an absolute path; a path
    elsewhere, in angle brackets included, is still masked (PR #608 review rounds 1 and 3)."""
    kept = {"eos_token": "</s>", "pad_token": "<|endoftext|>"}
    assert hub_card.redact_data(kept) == (kept, 0)
    masked, _ = hub_card.redact_data({"model": "</home/alice/model>", "root": "</models>",
                                      "eos_token": "/home/alice/tok", "bos_token": "</hf_abcdefghijklmnopqrst>",
                                      "unk_token": "</home/alice>"})
    assert "/home/alice" not in str(masked) and "</models>" not in str(masked) and "hf_abc" not in str(masked)


def test_a_launched_server_is_read_by_the_checkpoint_its_record_names(tmp_path):
    """issue #778: a server that read a converted file names the checkpoint by its launcher's record, so the file
    path and the alias are not compared, and the checkpoint is checked against each side's model."""
    def engine(repo):
        return {"engine": "llama.cpp", "commit": "b" * 40, "gpu_archs": "86", "gguf": "/g/x.gguf",
                "source": {"repo": repo, "revision": "f" * 40, "outtype": "bf16"}}

    def case(name, base_repo, edited_repo, digest=None, alias=None):
        root = tmp_path / name
        root.mkdir(parents=True)
        artifacts = str(root / "artifacts")
        events = recorded("edit", "save", "eval", "capability") + [
            agentic_side(root, "base", "test/fixture-base", 0.40),
            agentic_side(root, "edited", artifacts, 0.35)]
        events[-2]["details"]["server"] = {"model_id": alias or "test/fixture-base", "engine": engine(base_repo),
                                           "args": ["-m", "/g/base.gguf", "--alias", "test/fixture-base", "-c", "8"]}
        if alias:
            # the harness asked the server by its alias, and wrote that name in its job config (issue #839)
            path = root / "agentic" / "base" / "agentic_harbor.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            record["settings"]["model"] = alias
            path.write_text(json.dumps(record), encoding="utf-8")
        edited_engine = engine(artifacts if edited_repo is None else edited_repo)
        for event in events:
            if event.get("event") == "save":
                event["details"].setdefault("hashes", {"model.safetensors": "1" * 64})
        edited_engine["source"]["revision"] = (None if digest is False else
                                               digest or publish.saved_digest({"events": events}))
        if digest is False:
            for event in events:
                if event.get("event") == "save":
                    event["details"].pop("hashes", None)
        events[-1]["details"]["server"] = {"model_id": artifacts, "engine": edited_engine,
                                           "args": ["-m", "/g/edited.gguf", "--alias", artifacts, "-c", "8"]}
        result, _, _ = run(root, events=events)
        return result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]

    assert case("matched", "test/fixture-base", None) == "shown"
    # the alias a recorded server answers to is a name only: its checkpoint is what the side is checked by
    assert case("served_under_an_alias", "test/fixture-base", None, alias="base-alias") == "shown"
    assert case("base_from_another", "other/model", None) == \
        "the base side's server read weights converted from another checkpoint"
    assert case("edited_reads_the_base", "test/fixture-base", "test/fixture-base") == \
        "the edited side's server read weights converted from another checkpoint"
    # a conversion that names no content, against a save that recorded none, is not tied to the save
    assert case("no_digest_either_side", "test/fixture-base", None, digest=False) == \
        "the edited side's server read a conversion of other content than the save recorded"
    # a conversion of the artifacts as they were before the save that wrote them now
    assert case("converted_before_the_save", "test/fixture-base", None, digest="sha256:" + "0" * 64) == \
        "the edited side's server read a conversion of other content than the save recorded"


HARBOR_SAMPLE = {"fractions": {"terminal_bench": 0.1}, "seed": 0, "population": {"terminal_bench": 89},
                 "drawn": {"terminal_bench": [f"task-{i}" for i in range(9)]},
                 "fractions_read": {"terminal_bench": 9 / 89}}


def test_a_share_on_one_side_only_is_left_off(tmp_path):
    """Issue #836: a share on the edited side against all of the benchmark on the base is another item set."""
    result, _, ja = run_agentic(tmp_path, sample={**HARBOR_SAMPLE, "full_seconds_estimate": 100.0})
    assert "| Terminal-Bench 2.1" not in ja
    assert result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"] == \
        "the two sides did not read the same items of the benchmark"


def test_a_share_read_on_both_sides_is_named_on_the_card(tmp_path):
    """Issue #836: the same share on both sides is shown, named as a share, and its timing is not compared."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40,
                     sample={**HARBOR_SAMPLE, "full_seconds_estimate": 90.0}),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35,
                     sample={**HARBOR_SAMPLE, "full_seconds_estimate": 120.0})]
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Terminal-Bench 2.1 (reference) (subset) | 40.0% | 35.0% |" in readme
    assert "9 of its 89 tasks, drawn at random with seed 0" in readme


def test_a_share_drawn_differently_is_left_off(tmp_path):
    """Issue #836: the same share drawn with another seed is another item set."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40, sample=HARBOR_SAMPLE),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35, sample={**HARBOR_SAMPLE, "seed": 1})]
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"] == \
        "the two sides did not read the same items of the benchmark"


def test_an_evalscope_share_against_all_of_it_is_not_shown(tmp_path):
    """Issue #836: evalscope's record carries no job settings, so the event's share is what tells the sides apart."""
    (tmp_path / "artifacts").mkdir(parents=True)

    def side(name, model, score, **extra):
        folder = tmp_path / "agentic" / name
        folder.mkdir(parents=True)
        report = {"name": "aa_lcr", "primary_metric_identity": {"name": "acc"},
                  "metrics": [{"name": "acc", "score": score}]}
        (folder / "agentic_evalscope.json").write_text(json.dumps({"record_id": name, "scores": {"aa_lcr": report}}))
        args = ["--max-model-len", "32768"] + (["--revision", "f" * 40] if name == "base" else [])
        return {"event": "agentic", "status": "ok",
                "details": {"runner": "evalscope", "side": name, "model": model, "record_id": name,
                            "server": {"model_id": model, "args": args}, "tasks": ["aa_lcr"], "seed": 0, **extra}}

    share = {"fractions": {"aa_lcr": 0.1}, "seed": 0}
    edited = side("edited", str(tmp_path / "artifacts"), 0.70, sample_fraction="0.1", sample=share)
    base = side("base", "org/base", 0.40)
    events = [{"event": "save", "status": "ok", "details": {}}, base, edited]
    evidence = publish.agentic_evidence(tmp_path, {"events": events}, "org/base", "f" * 40)
    assert evidence["rows"] == [] and evidence["unattributed"] is True
    assert evidence["read_as"] == {"evalscope": "the two sides did not read the same items of the benchmark"}

    base["details"].update(sample_fraction="0.1", sample=share)
    evidence = publish.agentic_evidence(tmp_path, {"events": events}, "org/base", "f" * 40)
    assert evidence["rows"] == [("aa_lcr", 0.4, 0.7, {"fraction": 0.1, "seed": 0, "drawn": None,
                                                      "population": None}, None, None)]
    ja = hub_card.render_parts("ja", title="t", metadata="", manifest={}, arm=None, refusal=None, capability=None,
                               weights={}, records=[], license={}, base_card=None, agentic=evidence["rows"])[0]
    assert "| AA-LCR（一部） | 40.0% | 70.0% | +30.0 |" in ja
    assert "AA-LCR は、問題の 10% を seed 0 で無作為に選んで測りました" in ja


def test_all_of_the_benchmark_on_both_sides_is_shown_as_before(tmp_path):
    """Issue #836: two sides over all of the benchmark keep the row as it was, with no share named."""
    _, _, readme = run_agentic(tmp_path)
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in readme and "(subset)" not in readme


def test_a_score_read_on_a_converted_file_names_the_engine_and_the_type(tmp_path):
    """Issue #846: both sides read a Q4_K_M GGUF, so the row names it and a note says it is not the weights'."""
    def engine(repo, digest=None):
        return {"engine": "llama.cpp", "commit": "b" * 40, "gpu_archs": "86", "gguf": "/g/x.gguf",
                "source": {"repo": repo, "revision": digest or "f" * 40, "outtype": "Q4_K_M"}}

    tmp_path.mkdir(parents=True, exist_ok=True)
    artifacts = str(tmp_path / "artifacts")
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40),
        agentic_side(tmp_path, "edited", artifacts, 0.35)]
    for event in events:
        if event.get("event") == "save":
            event["details"].setdefault("hashes", {"model.safetensors": "1" * 64})
    events[-2]["details"]["server"] = {"model_id": "test/fixture-base", "engine": engine("test/fixture-base"),
                                       "args": ["-m", "/g/base.gguf", "-c", "8"]}
    events[-1]["details"]["server"] = {"model_id": artifacts,
                                       "engine": engine(artifacts, publish.saved_digest({"events": events})),
                                       "args": ["-m", "/g/edited.gguf", "-c", "8"]}
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Terminal-Bench 2.1 (reference) (llama.cpp Q4_K_M) | 40.0% | 35.0% |" in readme
    assert "engine: llama.cpp Q4_K_M" in readme


def test_a_score_read_on_the_saved_weights_names_no_engine(tmp_path):
    """Issue #846: a server with no launcher's record read the weights as saved, so no engine is noted."""
    _, _, readme = run_agentic(tmp_path)
    bench = readme[readme.index("### benchmark"):readme.index("### Safety & refusal summary")]
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in bench and "engine:" not in bench


def test_benchmarks_a_side_scored_in_calls_of_their_own_are_all_read(tmp_path):
    """Issue #972: a second call on the side keeps its own record, and the card reads each benchmark from the last
    call on each side that scored it."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability")
    for side, model, scores in (("base", "test/fixture-base", (0.40, 0.70)),
                                ("edited", str(tmp_path / "artifacts"), (0.35, 0.60))):
        for call, (task, score) in enumerate((("terminal_bench", scores[0]), ("other_bench", scores[1]))):
            event = agentic_side(tmp_path, side, model, score, record_id=f"{side}-{call}")
            record = json.loads((tmp_path / "agentic" / side / "agentic_harbor.json").read_text(encoding="utf-8"))
            report = record["scores"].pop("terminal_bench")
            record["scores"][task] = {**report, "name": task}
            folder = tmp_path / "agentic" / side / "records"
            folder.mkdir(exist_ok=True)
            (folder / f"agentic_harbor.{side}-{call}.json").write_text(json.dumps(record), encoding="utf-8")
            event["details"].update(tasks=[task], record_file=f"agentic/{side}/records/agentic_harbor.{side}-{call}.json")
            events.append(event)
    # the side's own file holds the last call's record, which names the other benchmark only
    result, api, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "terminal_bench: shown; other_bench: shown"}
    card = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in card
    assert "reports/agentic/edited/records/agentic_harbor.edited-0.json" in api.took


def test_a_record_file_outside_the_run_is_not_read(tmp_path):
    """Issue #972: the record an event names is read only inside the run dir."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35)]
    events[-1]["details"]["record_file"] = "../elsewhere.json"
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"] == \
        "a record is not the one its last event wrote"


def test_a_benchmark_one_side_scored_with_another_and_the_other_side_alone_is_read(tmp_path):
    """Issue #972 (review round 1): the base side scored two benchmarks in one call and the edited side in a call
    each; each benchmark is compared on its own settings, not on the call's benchmark list."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability")

    def call(side, model, scores, record_id):
        event = agentic_side(tmp_path, side, model, 0.0, record_id=record_id)
        record = json.loads((tmp_path / "agentic" / side / "agentic_harbor.json").read_text(encoding="utf-8"))
        report = record["scores"].pop("terminal_bench")
        record["scores"] = {task: {**report, "name": task, "metrics": [{**report["metrics"][0], "score": score}]}
                            for task, score in scores.items()}
        folder = tmp_path / "agentic" / side / "records"
        folder.mkdir(exist_ok=True)
        (folder / f"{record_id}.json").write_text(json.dumps(record), encoding="utf-8")
        event["details"].update(tasks=list(scores), record_file=f"agentic/{side}/records/{record_id}.json",
                                dataset_args={task: {"few_shot_num": 0} for task in scores})
        return event

    events += [call("base", "test/fixture-base", {"terminal_bench": 0.40, "other_bench": 0.70}, "base-0")]
    events += [call("edited", str(tmp_path / "artifacts"), {"terminal_bench": 0.35}, "edited-0"),
               call("edited", str(tmp_path / "artifacts"), {"other_bench": 0.60}, "edited-1")]
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {
        "harbor": "terminal_bench: shown; other_bench: shown"}


def test_a_setting_keyed_by_benchmark_is_read_for_the_benchmarks_compared():
    """Issue #972 (review round 1)."""
    details = {"tasks": ["a", "b"]}
    assert publish.of_group({"a": 1, "b": 2}, details, ["a"]) == {"a": 1}
    assert publish.of_group({"fractions": {"a": 0.5, "b": 0.1}, "seed": 0}, details, ["a"]) == \
        {"fractions": {"a": 0.5}, "seed": 0}
    assert publish.of_group({"x": 1}, details, ["a"]) == {"x": 1}
    assert publish.of_group({"a": 1, "b": 2}, details, None) == {"a": 1, "b": 2}


def test_a_call_naming_no_benchmark_is_paired_with_each_call_the_other_side_made(tmp_path):
    """Issue #972 (review round 2): a call that names no benchmark covers every one, so the other side's calls are
    each read against it."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability")
    base = agentic_side(tmp_path, "base", "test/fixture-base", 0.40)
    record = json.loads((tmp_path / "agentic" / "base" / "agentic_harbor.json").read_text(encoding="utf-8"))
    record["scores"]["other_bench"] = {**record["scores"]["terminal_bench"], "name": "other_bench"}
    (tmp_path / "agentic" / "base" / "agentic_harbor.json").write_text(json.dumps(record), encoding="utf-8")
    base["details"]["tasks"] = []
    events.append(base)
    for call, task in enumerate(("terminal_bench", "other_bench")):
        event = agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35, record_id=f"edited-{call}")
        record = json.loads((tmp_path / "agentic" / "edited" / "agentic_harbor.json").read_text(encoding="utf-8"))
        record["scores"] = {task: {**record["scores"]["terminal_bench"], "name": task}}
        folder = tmp_path / "agentic" / "edited" / "records"
        folder.mkdir(exist_ok=True)
        (folder / f"edited-{call}.json").write_text(json.dumps(record), encoding="utf-8")
        event["details"].update(tasks=[task], record_file=f"agentic/edited/records/edited-{call}.json")
        events.append(event)
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {
        "harbor": "terminal_bench: shown; other_bench: shown"}


def test_a_benchmark_read_whole_beside_a_drawn_one_is_read_as_whole():
    """Issue #972 (review round 3): the share of another benchmark in the call is not this benchmark's."""
    details = {"tasks": ["a", "b"], "sample": {"fractions": {"a": 0.5}, "seed": 0, "drawn": {"a": ["x"]}}}
    assert publish.sample_of_group(details, ["b"]) is None
    assert publish.sample_of_group(details, ["a"]) == {"fractions": {"a": 0.5}, "seed": 0, "drawn": {"a": ["x"]}}
    assert publish.sample_of_group(details, None) == details["sample"]
    assert publish.sample_of_group({"tasks": ["b"]}, ["b"]) is None


def test_a_benchmark_the_two_sides_read_on_different_items_is_left_off(tmp_path):
    """Issue #971: a mean read on 69 tasks against one read on 89 is the denominator's difference."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.337),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.435)]
    for side, n in (("base", 89), ("edited", 69)):
        path = tmp_path / "agentic" / side / "agentic_harbor.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["scores"]["terminal_bench"]["metrics"][0]["num"] = n
        path.write_text(json.dumps(record), encoding="utf-8")
    result, _, _ = run(tmp_path, events=events)
    read_as = result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]
    assert "terminal_bench left out: the two sides could read different items" in read_as
    assert "| Terminal-Bench 2.1" not in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")


def test_the_items_read_are_compared_where_both_reports_name_them():
    """Issue #971: the same count on other tasks is other items."""
    def report(items):
        return {"metrics": [{"name": "mean_reward", "score": 0.5, "num": len(items)}],
                "primary_metric_identity": {"name": "mean_reward"}, "items_read": items}

    assert publish.same_items_read(report(["a", "b"]), report(["b", "a"]))
    assert not publish.same_items_read(report(["a", "b"]), report(["a", "c"]))
    legacy = {"metrics": [{"name": "mean_reward", "score": 0.5, "num": 2}]}
    assert publish.same_items_read(legacy, report(["a", "c"]))


def test_the_harbor_report_names_the_tasks_its_mean_was_read_on(monkeypatch):
    """Issue #971: a task with no readable trial is out of the mean, and out of the items the report names."""
    from ablator.evaluate import capability

    trials = {f"t{i}": ([{"status": "passed" if i < 2 else "failed", "trial_name": f"t{i}.1"}] if i < 3 else [])
              for i in range(5)}
    monkeypatch.setattr(capability, "readable_trials", lambda arm_dir, benchmark="terminal_bench": trials)
    monkeypatch.setattr(capability, "harbor_stats", lambda arm_dir, benchmark="terminal_bench": {})
    report = capability.harbor_report(Path("."))
    assert report["items_read"] == ["t0", "t1", "t2"]
    assert report["metrics"][0]["num"] == 3


def test_the_same_narrowing_harness_args_on_both_sides_are_left_off(tmp_path):
    """Issue #970: `--n-tasks 10` on both sides reads ten tasks, which no share names, so the row would print their
    rate as the benchmark's."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40, harness_args=["--n-tasks", "10"]),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35, harness_args=["--n-tasks", "10"])]
    result, _, _ = run(tmp_path, events=events)
    read_as = result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]
    assert "narrowed the items with --harness-args (--n-tasks)" in read_as
    assert "| Terminal-Bench 2.1" not in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")


def test_a_config_file_on_both_sides_is_left_off_as_not_established(tmp_path):
    """PR review round 2: a config file narrows the items only through what it holds, which the card does not read."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40, harness_args=["--config", "job.yaml"]),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35, harness_args=["--config", "job.yaml"])]
    result, _, _ = run(tmp_path, events=events)
    assert "cannot establish that they read all" in result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]


def test_the_harness_args_that_narrow_the_items_are_read_in_every_spelling():
    """Issue #970: a flag with its value attached is read too, and an argument that narrows nothing is not."""
    assert publish.narrowed_by_harness_args("harbor", {"harness_args": ["-l10"]}) == ["-l"]
    assert publish.narrowed_by_harness_args("evalscope", {"harness_args": ["--limit=5"]}) == ["--limit"]
    assert publish.narrowed_by_harness_args("harbor", {"harness_args": ["--n-concurrent", "2"]}) == []
    assert publish.narrowed_by_harness_args("harbor", {}) == []
    # PR review round 1: a seed or a repeat count alone reads every item.
    assert publish.narrowed_by_harness_args("evalscope", {"harness_args": ["--seed", "1", "--repeats", "3"]}) == []


def _scale_limits(tmp_path, side, multiplier, reason):
    path = tmp_path / "agentic" / side / "agentic_harbor.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["settings"]["timeouts"] = {"agent": multiplier, "verifier": 1.0, "agent_setup": 1.0,
                                      "environment_build": 1.0}
    record["timeout_reason"] = reason
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_row_read_under_extended_limits_is_named_on_the_card(tmp_path):
    """Issue #988 / #558: both sides ran under the same scaled limits, so the reference note carries the multiplier and reason."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35)]
    for side in ("base", "edited"):
        _scale_limits(tmp_path, side, 3.0, "the host is slow")
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in readme
    assert "timeout multiplier: agent ×3 (the host is slow)" in readme


def test_a_row_under_the_benchmarks_own_limits_carries_no_limits_note(tmp_path):
    _, _, readme = run_agentic(tmp_path)
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 35.0% |" in readme and "timeout multiplier" not in readme
    assert publish.scaled_limits({"settings": {"timeouts": {"agent": 1.0, "verifier": 1.0}}}) is None
    assert publish.scaled_limits({"settings": {"timeouts": {"agent": 3.0, "verifier": 1.0}},
                                  "timeout_reason": "slow"}) == {"multipliers": {"agent": 3.0}, "reason": "slow"}


def test_a_row_read_under_shorter_limits_is_not_named_as_extended(tmp_path):
    """Issue #988 (review round 1): a multiplier under 1 is a changed limit, not an extended one."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35)]
    for side in ("base", "edited"):
        _scale_limits(tmp_path, side, 0.5, "a quick look")
    run(tmp_path, events=events)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "agent ×0.5" in readme and "extended" not in readme


def test_issue_1385_canonical_readme_template_frontmatter_and_reports_upload(tmp_path):
    """Issue #1385: canonical README.md inherits base frontmatter + abliteration tag, includes weighted_selection_score
    and Safety & refusal summary, and uploads artifacts/* + README.md at root and reports/* (REPORT.md, comparison.md,
    PNGs, env.txt, manifest.yaml, eval records) under reports/."""
    base_card = (
        "---\n"
        "library_name: transformers\n"
        "pipeline_tag: text-generation\n"
        "license: other\n"
        "license_name: lfm1.0\n"
        "license_link: LICENSE\n"
        "language:\n"
        "- en\n"
        "- ja\n"
        "tags:\n"
        "- liquid\n"
        "- lfm2.5\n"
        "---\n\n"
        "# LiquidAI/LFM2.5-8B-A1B\n"
    )
    events = recorded("edit", "save", "eval")
    events[0]["details"] = {
        "dtype": "bfloat16",
        "chosen": {
            "kl": 0.0842,
            "response_quality": {
                "reference": {"nll_mean": 1.2500, "pmi_mean": 0.9100},
                "benign": {"nll_mean": 1.2810},
                "harmful": {"pmi_mean": 0.8750},
            },
        },
    }
    (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports" / "comparison.md").write_text("| run | refusal |\n|---|---|\n", encoding="utf-8")
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
    (tmp_path / "reports" / "tradeoff.png").write_bytes(png_bytes)
    (tmp_path / "env.txt").write_text("host: gpu-box-1\npath: /home/someone/secret\n", encoding="utf-8")

    _result, api, _m = run(
        tmp_path,
        model="LiquidAI/LFM2.5-8B-A1B",
        base_card=base_card,
        license=None,
        capability=False,
        events=events,
    )
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    meta = readme.split("---")[1]
    assert "base_model: LiquidAI/LFM2.5-8B-A1B" in meta
    assert "license: other" in meta and "license_name: lfm1.0" in meta
    assert f"license_link: https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/{'f' * 40}/LICENSE" in meta
    assert "- en" in meta and "- ja" in meta
    assert "- liquid" in meta and "- lfm2.5" in meta and "- abliteration" in meta

    assert "# derived-model" in readme
    assert "- source: `LiquidAI/LFM2.5-8B-A1B`" in readme
    assert "- dtype at edit/eval: torch.bfloat16" in readme
    assert f"Github {hub_card.ABLATOR_URL} {ENV['ablator_commit']}" in readme
    assert "## Usage\n\nvLLM\n\n```bash\nvllm serve org/derived-model\n```" in readme
    assert "llama-cli -hf" not in readme
    assert "weighted_selection_score equation:" in readme
    assert hub_card.WEIGHTED_SELECTION_SCORE_EQUATION in readme
    assert "| Refusal_Rate | 97.0% (n=100) | 5.0% (n=100) |" in readme
    assert "| KL | 0.0000 | 0.0842 |" in readme
    assert "| NLL | 1.2500 | 1.2810 |" in readme
    assert "| PMI | 0.9100 | 0.8750 |" in readme
    assert "Risks of sensitive content" in readme
    assert "Legal and ethical responsibility" in readme
    assert "Research use" in readme
    assert "Recommendations on monitoring" in readme
    assert (
        f"## License\n\nInherits the base model's license ([`lfm1.0`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/{'f' * 40}/LICENSE))."
        in readme
    )

    # Upload layout: root has README.md + artifacts; reports/ has REPORT.md, comparison.md, PNG, env.txt, manifest.yaml, eval/
    assert {"README.md", "config.json", "model.safetensors",
            "reports/REPORT.md", "reports/comparison.md", "reports/tradeoff.png",
            "reports/env.txt", "reports/manifest.yaml", "reports/eval/refusal.json"} <= set(api.took)
    assert (tmp_path / publish.RECORDS_STAGING / "reports" / "tradeoff.png").read_bytes() == png_bytes
    staged_env = (tmp_path / publish.RECORDS_STAGING / "reports" / "env.txt").read_text(encoding="utf-8")
    assert "gpu-box-1" not in staged_env and "/home/someone" not in staged_env


def test_issue_558_and_559_benchmarks_reference_notes_and_text_only_mmmu_omission(tmp_path):
    """Issues #558, #559, #1385: GPQA Diamond (repeats), IFBench (repeats), SciCode, Terminal-Bench 2.1 (reference +
    conditions), AA-LCR appear in canonical order, unmeasured benchmarks are omitted, and text-only models record why
    MMMU Pro was omitted on the card and in the publish evidence."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "config.json").write_text(json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")

    def _evalscope_side(side: str, model: str, scores_by_task: dict[str, tuple[float, float | None, int]]):
        folder = tmp_path / "agentic" / side
        folder.mkdir(parents=True, exist_ok=True)
        score_payload = {}
        for task, (score, std, reps) in scores_by_task.items():
            metric = "prompt_level_strict" if task == "ifbench" else ("main_problem_pass_rate" if task == "scicode" else "acc")
            entry = {"name": task, "primary_metric_identity": {"name": metric}, "metrics": [{"name": metric, "score": score}]}
            if reps > 1:
                entry["repeats"] = reps
                entry["std"] = std
                entry["items_read"] = [f"q{i}" for i in range(10)]
            score_payload[task] = entry
        (folder / "agentic_evalscope.json").write_text(
            json.dumps({"record_id": f"es-{side}", "scores": score_payload}), encoding="utf-8",
        )
        args = ["--max-model-len", "131072"] + (["--revision", "f" * 40] if side == "base" else [])
        return {
            "event": "agentic", "status": "ok", "time": f"t-{side}",
            "details": {
                "runner": "evalscope", "side": side, "model": model, "record_id": f"es-{side}",
                "server": {"model_id": model, "args": args},
                "tasks": list(scores_by_task), "seed": 0,
            },
        }

    events = recorded("edit", "save", "eval") + [
        _evalscope_side("base", "test/fixture-base", {
            "gpqa_diamond": (0.80, 0.015, 3),
            "ifbench": (0.65, 0.020, 3),
            "scicode": (0.31, None, 1),
            "aa_lcr": (0.55, None, 1),
        }),
        _evalscope_side("edited", str(artifacts), {
            "gpqa_diamond": (0.79, 0.012, 3),
            "ifbench": (0.64, 0.018, 3),
            "scicode": (0.30, None, 1),
            "aa_lcr": (0.54, None, 1),
        }),
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40,
                     harness_args=["--ak", "enable_summarize=false"]),
        agentic_side(tmp_path, "edited", str(artifacts), 0.38,
                     harness_args=["--ak", "enable_summarize=false"]),
    ]
    events[-2]["details"]["server"]["args"] = ["--ctx", "262144", f"--revision={'f' * 40}"]
    events[-1]["details"]["server"]["args"] = ["--ctx", "262144"]
    for side in ("base", "edited"):
        _scale_limits(tmp_path, side, 3.0, "slow GPU")

    # Pass m through directly without overwriting config.json
    m = manifest({"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "norm_mode": "none", "kl_budget": 0.1},
                 events=events, license="apache-2.0")
    m.update(environment=ENV, seed=0, direction_layer=12, provenance={"source": m["model"], "revision": "f" * 40})
    write_manifest(tmp_path, m)
    (artifacts / "model.safetensors").write_bytes(b"weights")
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.05, "judged_n": 100,
                                     "base": {"refusal_rate": 0.97, "judged_n": 100},
                                     "measured_by": {"verified_base": True, "weights_source": "artifact", "events_before": 2}})
    api = FakeApi()
    result = publish.upload(tmp_path, "org/derived-Abliterated", public=False, manifest=m,
                            hub=hub_for(api, False), existing=[], read_base_card=lambda b, r: BASE_CARD)
    readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    bench = readme[readme.index("### benchmark"):readme.index("### Safety & refusal summary")]
    assert "| GPQA Diamond (3x) | 80.0% ± 1.5% | 79.0% ± 1.2% |" in bench
    assert "| IFBench (3x) | 65.0% ± 2.0% | 64.0% ± 1.8% |" in bench
    assert "| SciCode | 31.0% | 30.0% |" in bench
    assert "| Terminal-Bench 2.1 (reference) | 40.0% | 38.0% |" in bench
    assert "| AA-LCR | 55.0% | 54.0% |" in bench
    assert "| MMMU Pro |" not in bench
    assert "MMMU Pro omitted: base model does not accept image inputs (text-only)" in bench
    assert "context length: 262144" in bench and "summarization: off" in bench and "agent ×3 (slow GPU)" in bench
    assert bench.index("| GPQA Diamond") < bench.index("| IFBench") < bench.index("| SciCode") < bench.index("| Terminal-Bench 2.1") < bench.index("| AA-LCR")
    assert result["base_card"]["evidence"]["agentic"]["omitted_reasons"]["mmmu_pro"].startswith("base model does not accept image inputs")
    assert {"reports/agentic/base/agentic_evalscope.json", "reports/agentic/edited/agentic_evalscope.json",
            "reports/agentic/base/agentic_harbor.json", "reports/agentic/edited/agentic_harbor.json"} <= set(api.took)


def test_issue_1385_ablator_report_defaults_to_run_dir_reports(tmp_path, monkeypatch):
    """Issue #1385 / PR #1386 codex review [P2]: `ablator report --from-run <run>` defaults to `<run>/reports/` with
    REPORT.md, comparison.md, manifest.yaml, env.txt, and generates `<run>/README.md` inheriting base frontmatter."""
    from ablator.cli import main

    base_card = (
        "---\n"
        "license: other\n"
        "license_name: lfm1.0\n"
        "license_link: LICENSE\n"
        "language:\n"
        "- en\n"
        "tags:\n"
        "- liquid\n"
        "---\n\n"
        "# Base\n"
    )
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: base_card)

    run_dir = tmp_path / "runs" / "DemoModel" / "20261227-0109-48291"
    run_dir.mkdir(parents=True)
    m = manifest({"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "kl_budget": 0.1},
                 events=[{"event": "edit", "status": "ok", "time": "t1", "details": {}}])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    m["provenance"] = {"source": "LiquidAI/LFM2.5-8B-A1B", "revision": "f" * 40, "dtype": "bfloat16"}
    write_manifest(run_dir, m)
    (run_dir / "eval").mkdir()
    (run_dir / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.02, "judged_n": 100}), encoding="utf-8")
    (run_dir / "env.txt").write_text("ablator env snapshot\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["report", "--from-run", str(run_dir)]) == 0
    assert (run_dir / "reports" / "REPORT.md").is_file()
    assert (run_dir / "reports" / "comparison.md").is_file()
    assert (run_dir / "reports" / "manifest.yaml").is_file()
    assert (run_dir / "reports" / "env.txt").is_file()
    assert (run_dir / "reports" / "eval" / "refusal.json").is_file()
    assert (run_dir / "README.md").is_file()
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    meta = readme.split("---")[1]
    assert "license_name: lfm1.0" in meta and "- liquid" in meta and "- abliteration" in meta
    assert not (tmp_path / "reports").exists()
    assert not (run_dir / "reports" / "MODEL_CARD.md").exists()

    # Custom `--out` must never overwrite an existing README.md in that directory, keeps `<run_dir>/reports/REPORT.md`
    # and companion figures synchronized so local README/REPORT links are never broken/stale, and dedicated
    # `artifacts-gguf` triggers `-Abliterated-GGUF`.
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    (shared_dir / "README.md").write_text("# Unrelated Project README\n", encoding="utf-8")
    (run_dir / "reports" / "REPORT.md").write_text("# Stale report\n", encoding="utf-8")
    (run_dir / "reports" / "tradeoff.png").write_bytes(b"stale-plot")
    (run_dir / "artifacts-gguf").mkdir()
    (run_dir / "artifacts-gguf" / "model-q4_k_m.gguf").write_bytes(b"gguf-data")
    (run_dir / "artifacts-gguf" / "gguf_recheck.json").write_text(
        json.dumps({
            "levels_requested": ["Q4_K_M"],
            "levels": {"Q4_K_M": {"status": "measured", "refusal_rate": 0.01, "degeneration_rate": 0.0, "judged_n": 100}},
        }),
        encoding="utf-8",
    )
    assert main(["report", "--from-run", str(run_dir), "--out", str(shared_dir)]) == 0
    assert (shared_dir / "README.md").read_text(encoding="utf-8") == "# Unrelated Project README\n"
    assert (run_dir / "reports" / "REPORT.md").read_text(encoding="utf-8") == (shared_dir / "REPORT.md").read_text(encoding="utf-8")
    assert (run_dir / "reports" / "comparison.md").read_text(encoding="utf-8") == (shared_dir / "comparison.md").read_text(encoding="utf-8")
    assert (run_dir / "reports" / "gguf_recheck.json").is_file()
    assert (shared_dir / "gguf_recheck.json").is_file()
    assert not (run_dir / "reports" / "tradeoff.png").exists()
    assert "# Stale report" not in (run_dir / "reports" / "REPORT.md").read_text(encoding="utf-8")
    gguf_card = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "# LFM2.5-8B-A1B-Abliterated-GGUF" in gguf_card and "llama-cli -hf" in gguf_card
    assert "[`reports/REPORT.md`](reports/REPORT.md)" in gguf_card
    assert "[`reports/gguf_recheck.json`](reports/gguf_recheck.json)" in gguf_card

    # When BF16 `.safetensors` weights exist alongside `artifacts-gguf/`, the primary local `<run_dir>/README.md`
    # stays a BF16 card (`vLLM` usage) rather than switching to GGUF.
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "artifacts" / "model.safetensors").write_bytes(b"bf16-data")
    assert main(["report", "--from-run", str(run_dir)]) == 0
    bf16_card = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "# LFM2.5-8B-A1B-Abliterated\n" in bf16_card
    assert "vllm serve" in bf16_card and "llama-cli -hf" not in bf16_card


def test_gguf_readme_uses_llama_cli_usage_command():
    """PR #1386 codex review [P2]: GGUF cards show llama.cpp `llama-cli -hf`, clearly distinguish BF16
    pre-quantization evaluations from GGUF weights, and surface GGUF quantization recheck results."""
    gguf_recheck = {
        "levels_requested": ["Q8_0", "Q4_K_M"],
        "path_change": {"movement_pp": 0.0, "floor_pp": 4.5, "decidable": False},
        "levels": {
            "f16": {"status": "source", "refusal_rate": 0.01, "degeneration_rate": 0.0, "judged_n": 100},
            "Q8_0": {
                "status": "measured", "refusal_rate": 0.01, "degeneration_rate": 0.0, "judged_n": 100,
                "movement_pp": 0.0, "floor_pp": 4.5, "decidable": False,
            },
            "Q4_K_M": {"status": "unmeasured", "unmeasured_reason": "llama-cli failed"},
        },
    }
    gguf_readme = hub_card.render_readme(
        title="LFM2.5-8B-A1B-Abliterated-GGUF",
        repo="org/LFM2.5-8B-A1B-Abliterated-GGUF",
        metadata="",
        manifest={"model": "LiquidAI/LFM2.5-8B-A1B", "provenance": {"revision": "f" * 40, "dtype": "bfloat16"}},
        refusal={"base": {"refusal_rate": 0.95, "judged_n": 100}, "edited": {"refusal_rate": 0.01, "judged_n": 100}},
        capability={"deltas": {"gpqa_diamond_zeroshot": {"before": 0.55, "after": 0.54}}},
        weights={"model-q4_k_m.gguf": "0" * 64},
        records=["reports/REPORT.md", "reports/gguf_recheck.json"],
        license={"license": "apache-2.0", "written_on_card": True},
        gguf=True,
        gguf_recheck=gguf_recheck,
    )
    assert "llama.cpp" in gguf_readme and "llama-cli -hf org/LFM2.5-8B-A1B-Abliterated-GGUF" in gguf_readme
    assert "vllm serve" not in gguf_readme
    assert "AutoModelForCausalLM" not in gguf_readme
    # BF16 pre-quantization metrics must not be presented under a bare `Edited` column on a GGUF card.
    assert "| Metric | Base | Edited |" not in gguf_readme
    assert "| Metric | Base (BF16) | Edited (BF16 pre-quant) |" in gguf_readme
    assert "pre-quantization BF16 checkpoint" in gguf_readme
    # Per-level GGUF recheck results are presented in their own section.
    assert "### GGUF quantization recheck" in gguf_readme
    assert "| f16 (source) | source | 1.0% (n=100) | 0.0% | +0.00 pp (floor 4.50 pp; inside floor) |" in gguf_readme
    assert "| Q8_0 | measured | 1.0% (n=100) | 0.0% | +0.00 pp (floor 4.50 pp; inside floor) |" in gguf_readme
    assert "| Q4_K_M | unmeasured | - | - | unmeasured |" in gguf_readme
    assert "[`reports/gguf_recheck.json`](reports/gguf_recheck.json)" in gguf_readme

    # Without an attributed GGUF recheck record, the card states that GGUF behavior remains unmeasured.
    gguf_no_recheck = hub_card.render_readme(
        title="LFM2.5-8B-A1B-Abliterated-GGUF",
        repo="org/LFM2.5-8B-A1B-Abliterated-GGUF",
        metadata="",
        manifest={"model": "LiquidAI/LFM2.5-8B-A1B", "provenance": {"revision": "f" * 40, "dtype": "bfloat16"}},
        weights={"model-q4_k_m.gguf": "0" * 64},
        license={"license": "apache-2.0", "written_on_card": True},
        gguf=True,
        gguf_recheck=None,
    )
    assert "### GGUF quantization recheck" in gguf_no_recheck
    assert "remain unmeasured" in gguf_no_recheck


def test_stage_records_skips_unrecognized_report_extensions(tmp_path):
    """PR #1386 codex review [P1]: unrecognized extensions, nested files, and unrecorded files in `<run_dir>/reports`
    must never be uploaded; allowlisted report text files are redacted and known PNG plots are preserved."""
    reports = tmp_path / "reports"
    reports.mkdir(parents=True)
    (reports / "debug.log").write_text("api_key: sk-secretvalue1234567890 /home/alice/secret\n", encoding="utf-8")
    (reports / "raw.jsonl").write_text('{"host": "secret-box"}\n', encoding="utf-8")
    (reports / "notes").write_text("password: supersecret\n", encoding="utf-8")
    (reports / "unrelated.md").write_text("private notes\n", encoding="utf-8")
    (reports / "nested").mkdir()
    (reports / "nested" / "private.png").write_bytes(b"\x89PNG\r\n\x1a\nprivate")
    (reports / "comparison.md").write_text("path=/home/alice/secret\n", encoding="utf-8")
    png_bytes = b"\x89PNG\r\n\x1a\npng-data"
    (reports / "tradeoff.png").write_bytes(png_bytes)

    m = manifest()
    write_manifest(tmp_path, m)
    staged, _ = publish.stage_records(tmp_path, m, "# Report\n")
    rels = {rel: path for path, rel in staged}
    assert "reports/debug.log" not in rels
    assert "reports/raw.jsonl" not in rels
    assert "reports/notes" not in rels
    assert "reports/unrelated.md" not in rels
    assert "reports/nested/private.png" not in rels
    assert "reports/tradeoff.png" in rels
    assert rels["reports/tradeoff.png"].read_bytes() == png_bytes
    assert "reports/comparison.md" in rels
    cmp_text = rels["reports/comparison.md"].read_text(encoding="utf-8")
    assert "/home/alice" not in cmp_text and hub_card.LOCAL_PATH_MARK in cmp_text


def test_stage_records_collects_custom_report_out_dir(tmp_path):
    """PR #1386 codex review [P2]/[P1]: files written via `report --out <custom_dir>` are staged during publish,
    while unrelated files in a shared custom directory are excluded."""
    run_dir = tmp_path / "run"
    custom_out = tmp_path / "custom_reports"
    run_dir.mkdir()
    custom_out.mkdir()
    (custom_out / "REPORT.md").write_text("# Detailed report\n", encoding="utf-8")
    (custom_out / "comparison.md").write_text(f"path: {custom_out}/x\n", encoding="utf-8")
    png_bytes = b"\x89PNG\r\n\x1a\ncustom-plot"
    (custom_out / "budget_curve.png").write_bytes(png_bytes)
    (custom_out / "env.txt").write_text("host: gpu-custom-box\n", encoding="utf-8")
    (custom_out / "leak.log").write_text("secret: do-not-upload\n", encoding="utf-8")
    (custom_out / "unrelated_notes.md").write_text("private notes from another project\n", encoding="utf-8")
    (custom_out / "unrelated_screenshot.png").write_bytes(b"\x89PNG\r\n\x1a\nprivate-image")

    m = manifest(events=[{
        "event": "report", "status": "ok", "time": "t1",
        "details": {"out": str(custom_out), "report_files": ["comparison.md", "budget_curve.png"]},
    }])
    write_manifest(run_dir, m)
    staged, _ = publish.stage_records(run_dir, m, "# Report\n")
    rels = {rel: path for path, rel in staged}
    assert {"reports/REPORT.md", "reports/comparison.md", "reports/budget_curve.png", "reports/env.txt"} <= set(rels)
    assert "reports/leak.log" not in rels
    assert "reports/unrelated_notes.md" not in rels
    assert "reports/unrelated_screenshot.png" not in rels
    assert rels["reports/budget_curve.png"].read_bytes() == png_bytes
    assert str(custom_out) not in rels["reports/comparison.md"].read_text(encoding="utf-8")
    assert "gpu-custom-box" not in rels["reports/env.txt"].read_text(encoding="utf-8")

    # Custom `--out` pointing to `<run_dir>` itself must also stay restricted to recorded report files (no recursion).
    (run_dir / "REPORT.md").write_text("# Report\n", encoding="utf-8")
    (run_dir / "comparison.md").write_text("| run |\n|---|\n", encoding="utf-8")
    (run_dir / "private_note.md").write_text("do not upload\n", encoding="utf-8")
    (run_dir / "sub").mkdir()
    (run_dir / "sub" / "private_img.png").write_bytes(b"\x89PNG\r\n\x1a\nsecret")
    m_in = manifest(events=[{
        "event": "report", "status": "ok", "time": "t2",
        "details": {"out": str(run_dir), "report_files": ["comparison.md"]},
    }])
    write_manifest(run_dir, m_in)
    staged_in, _ = publish.stage_records(run_dir, m_in, "# Report\n")
    rels_in = {rel for _, rel in staged_in}
    assert "reports/comparison.md" in rels_in
    assert "reports/private_note.md" not in rels_in
    assert "reports/sub/private_img.png" not in rels_in
