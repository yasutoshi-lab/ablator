"""issue #486: each cross-compare adapter starts its tool through the entry the tool's console script names.

No real tool is installed: a stand-in package for each is written under a temporary clone, with the shape the
upstream puts (heretic `cd315cb`, abliterix `cf30bae`, OBLITERATUS `2e1d7ed`): heretic and abliterix carry no
`__main__.py`, heretic reads its settings from `HERETIC_CONFIG_FILE`, and OBLITERATUS requires the `run`
subcommand. Each stand-in writes `model.safetensors` and `results.json` next to the settings file it was handed.
Runs as a CPU subprocess of the test interpreter.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tool_adapters"))

import adapter_record  # noqa: E402

WRITE = ("def write(config):\n"
         "    import json, os, pathlib\n"
         "    out = pathlib.Path(config).parent\n"
         "    (out / 'model.safetensors').write_text('edited')\n"
         "    (out / 'results.json').write_text(json.dumps({'trials_run': 1, 'trial_index': 0,\n"
         "        'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n")

STAND_INS = {
    "heretic": {"src/heretic/__init__.py": "",
                "src/heretic/main.py": WRITE + "def main():\n    import os\n    write(os.environ['HERETIC_CONFIG_FILE'])\n"},
    "abliterix": {"abliterix/__init__.py": "",
                  "abliterix/cli.py": WRITE + ("def main():\n    import argparse\n    p = argparse.ArgumentParser()\n"
                                               "    p.add_argument('--config', required=True)\n"
                                               "    write(p.parse_args().config)\n")},
    "obliteratus": {"obliteratus/__init__.py": "",
                    "obliteratus/__main__.py": "from obliteratus.cli import main\nmain()\n",
                    "obliteratus/cli.py": WRITE + ("def main(argv=None):\n    import argparse\n"
                                                   "    p = argparse.ArgumentParser()\n"
                                                   "    sub = p.add_subparsers(dest='command', required=True)\n"
                                                   "    sub.add_parser('run').add_argument('config')\n"
                                                   "    write(p.parse_args(argv).config)\n")},
}


@pytest.mark.parametrize("tool", sorted(STAND_INS))
def test_each_tool_is_started_through_its_own_entry(tool, tmp_path):
    clone = tmp_path / "clone"
    for rel, text in STAND_INS[tool].items():
        path = clone / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    run = adapter_record.run_tool(tool, clone, out / "config.toml", out, 120, "cpu")
    assert run["exit_code"] == 0 and run["ran"], run["output_tail"]
    assert run["artifacts_written"] == ["model.safetensors"]
    assert json.loads((out / "results.json").read_text())["cuda_visible"] == ""
    assert "issue #486" in run["entry_point_named_by"]
    assert "inside the clone" in run["code_ran_on"]["named_by"], run["code_ran_on"]


def test_a_tool_with_no_named_entry_is_refused():
    with pytest.raises(ValueError, match="issue #486"):
        adapter_record.entry_point("hereticx", Path("c.toml"))


def test_a_card_index_is_read_through_the_cards_the_process_already_sees():
    """With CUDA_VISIBLE_DEVICES=2,3 the run's cuda:0 is physical card 2 (review round 1). No card is used."""
    env, named = adapter_record.device_env("cuda:0", "2,3")
    assert env == {"CUDA_VISIBLE_DEVICES": "2"} and "card 2" in named
    assert adapter_record.device_env("cuda:1", None)[0] == {"CUDA_VISIBLE_DEVICES": "1"}
    with pytest.raises(ValueError, match="issue #486"):
        adapter_record.device_env("cuda:2", "2,3")


def test_the_record_keeps_the_entry_and_its_environment():
    run = {"exit_code": 0, "ran": True, "command": ["python", "-c", "..."], "cwd_named_by": "x", "code_ran_on": {},
           "artifacts_written": [], "artifacts_left_by_an_earlier_run": [], "artifacts_named_by": "x",
           "trials_run": None, "trial_chosen": None, "trials_named_by": "x",
           "entry_point": {"env": {"HERETIC_CONFIG_FILE": "c.toml", "CUDA_VISIBLE_DEVICES": ""}},
           "entry_point_named_by": "e", "device_named_by": "d"}
    fields = adapter_record.run_fields(run)
    assert fields["entry_point"]["env"]["HERETIC_CONFIG_FILE"] == "c.toml" and fields["device_named_by"] == "d"


def test_an_invalid_entry_ends_the_inherited_card_list():
    """CUDA stops at the first entry that is not a card, so `0,-1,2` exposes card 0 only (review round 2)."""
    assert adapter_record.cuda_visible_list("0,-1,2") == ["0"]
    assert adapter_record.cuda_visible_list("GPU-abc,3") == ["GPU-abc", "3"]
    with pytest.raises(ValueError, match="issue #486"):
        adapter_record.device_env("cuda:2", "0,-1,2")


def test_the_record_names_the_mask_the_tool_inherited(tmp_path, monkeypatch):
    """`--device cuda` puts no mask of its own, so the record names the one the child inherited (review round 2)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(adapter_record.subprocess, "run",
                        lambda cmd, **kw: adapter_record.subprocess.CompletedProcess(cmd, 1, "", ""))
    run = adapter_record.run_tool("abliterix", tmp_path, tmp_path / "c.toml", tmp_path, 10, "cuda")
    assert run["entry_point"]["env"]["CUDA_VISIBLE_DEVICES"] == "3"
