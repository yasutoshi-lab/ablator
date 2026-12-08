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
