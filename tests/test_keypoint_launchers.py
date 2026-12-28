"""Verify worker isolation without starting model jobs or real wake processes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("kind,exit_code", [
    ("intent", 0), ("controls", 0), ("diagnosis", 0), ("review", 0),
    ("train", 0), ("train", 17), ("intent", 23), ("expanded", 0), ("expanded", 17),
])
def test_tmux_worker_survives_source_replacement(tmp_path, kind, exit_code):
    root = tmp_path / "navigation project"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    runs = root / "runs"
    for name in ("map_point_policy_joint_c8", "static_map_spatial_c9"):
        (runs / name).mkdir(parents=True)
        (runs / name / "source.path").write_text(str(root))
    words = runs / "v3_research/rxr-scratch-checks/en/data/words"
    words.mkdir(parents=True)
    (words / "metadata.json").write_text("{}")
    data = runs / "input"
    dependencies = [runs / n for n in ("map_point_policy_r2r_iteration_08",
                    "map_point_policy_r2r_iteration_09", "abc-ab08", "input", "abc-c08")]
    for folder in dependencies:
        folder.mkdir()
        (folder / "runner.pid").write_text("1")

    def executable(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o700)

    executable(root / ".local/share/research-tools/codex_wake_on_result.py", 'test "$3" = --probe')
    executable(root / "bin/git", "echo test-revision")
    executable(root / "bin/tmux", """
if [[ "$1" == new-window ]]; then
  echo "${!#}" >> "$HOME/windows"
  echo 123
fi""")
    for env in (".sim", ".model"):
        path = root / env / "bin/python"
        path.parent.mkdir(parents=True)
        path.symlink_to(sys.executable)
    program = dict(intent="keypoint_intent", controls="keypoint_controls",
                   diagnosis="keypoint_diagnose", review="keypoint_joint_review", train="train_k4",
                   expanded="train_keypoint_mix")[kind]
    audit = "audit" if kind == "expanded" else "audit-r2r"
    (scripts / "rxr_fit_pool.py").write_text(f"import sys\nassert sys.argv[1]=='{audit}'")
    (scripts / (program + ".py")).write_text(
        'import json, os, sys\nfrom pathlib import Path\n'
        'assert Path.cwd() == Path.home()\n'
        'Path("called").write_text(json.dumps(sys.argv))\n'
        f'raise SystemExit({exit_code})\n'
    )
    name = "train_k4.sh" if kind in {"train", "expanded"} else "keypoint_experiment.sh"
    launcher = scripts / name
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / name, launcher)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts/keypoint_paths.cpp", scripts / "keypoint_paths.cpp")
    out = runs / "regression"
    args = [out, "--initialize-from", data] if kind == "train" else [out.name, kind, data]
    if kind == "expanded":
        args = [out, "--expanded", data]
        if exit_code == 0:
            args.extend(["--max-epochs", "12", "--resume-from", data / "joint-02"])
        else:
            (scripts / "keypoint_wait.py").write_text(
                'from pathlib import Path\nimport sys\n'
                'assert sys.argv[2:]==["--markers","r2r-joint-04.exit","--pids","1"]\n'
                'Path("waited").write_text(sys.argv[1])')
            args.extend(["--wait-for-stage", data / "r2r-joint-04.exit", "--resume-from", data / "joint-03"])
    env = dict(os.environ, HOME=str(root), PATH=str(root / "bin") + os.pathsep + os.environ["PATH"],
               CODEX_THREAD_ID="test-thread")
    subprocess.run(["bash", launcher, *args], env=env, check=True, cwd=tmp_path)
    worker, wake = (root / "windows").read_text().splitlines()
    wake_script = (out / "wake.sh").read_text()
    assert (out / "code/keypoint_paths.cpp").read_bytes() == (scripts / "keypoint_paths.cpp").read_bytes()
    assert "wake.sh" in wake and "--progress-interval 3600" in wake_script
    assert "reports/navigation/研究问题与证据.md" in wake_script
    assert "runs/v3_research/PLAN.md" in wake_script
    if kind in {"train", "expanded"}:
        assert "每轮检查训练速度" in wake_script
        assert "修改代码加速" in wake_script
    # Emulate a checkout while the worker is queued, then execute the exact tmux command.
    for path in scripts.iterdir():
        path.write_text("exit 99\n")
    result = subprocess.run(["bash", "-c", worker], cwd=tmp_path, env=env)
    assert result.returncode == int((out / "runner.exit").read_text()) == exit_code
    if kind == "expanded" and exit_code != 0:
        assert (root / "waited").read_text() == str(data)
        del args[3:5]
    extra = {"train": [out, "--initialize-from", data], "expanded": [out, data, *args[3:]], "review": [out, *dependencies],
             "diagnosis": [dependencies[0], data, out]}.get(kind, [data, out])
    assert json.loads((root / "called").read_text()) == [
        str(out / "code" / (program + ".py")), *map(str, extra)
    ]
