"""Record capture provenance separately from the revision of frozen artifacts."""
from pathlib import Path
import subprocess

_ROOT = Path(__file__).resolve().parents[1]


def code_revision():
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(_ROOT), *args], check=True,
                                  capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("mapping requires a committed Git checkout") from error

    if Path(git("rev-parse", "--show-toplevel")).resolve() != _ROOT:
        raise ValueError("mapping requires its own committed Git checkout")
    revision = git("rev-parse", "--verify", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal", "--", "cognitive_vln", "scripts", "pyproject.toml"):
        raise ValueError("commit source changes before starting or resuming an experiment")
    return revision


def recorded_revision(metadata):
    revision = metadata.get("code_revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("experiment code revision missing")
    return revision


def capture_revisions(metadata):
    """The capture writer changes on resume. The original run options do not."""
    last = recorded_revision(metadata)
    history = metadata.get("code_revisions", [last])
    if (not isinstance(history, list) or not history or history[-1] != last
            or any(not isinstance(r, str) or not r.strip() for r in history)):
        raise ValueError("invalid capture code revision history")
    return list(history)


def require_current_revision(metadata, revision=None):
    current = code_revision() if revision is None else revision
    if metadata.get("code_revision") != current:
        raise ValueError("experiment code revision missing or changed; start a new run with the current code")
    return current
