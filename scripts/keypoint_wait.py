"""Wait for successful experiment stages without initializing model dependencies."""

import argparse
import os
from pathlib import Path
import select


def exit_if_paused(directory):
    """Leave the marker in place and release resources until an explicit restart."""
    if (directory / "user-paused.json").exists():
        print("Paused by user, exiting", directory, flush=True)
        # A successful exit would allow a dependent shell to start the next job.
        raise SystemExit(75)


def wait(directory, markers, pids):
    if len(markers) != len(pids) or not markers:
        raise ValueError("Each stage requires its process ID")
    if any(Path(name).name != name or not name.endswith(".exit") for name in markers):
        raise ValueError("Stage markers must be exit filenames")
    poller = select.poll()
    fds = {}
    exited = set()
    registered = set()
    print("Waiting for stages", str(directory), markers, flush=True)
    try:
        while True:
            exit_if_paused(directory)
            pending = []
            for name, pid in zip(markers, pids, strict=True):
                path = directory / name
                if path.exists() and path.read_text().strip():
                    code = int(path.read_text().strip())
                    if code != 0:
                        raise RuntimeError(f"Stage {name} failed with {code}")
                    continue
                if pid in exited:
                    raise RuntimeError(f"Process {pid} exited without {name}")
                pending.append((name, pid))
            if not pending:
                return
            for _, pid in pending:
                if pid in registered:
                    continue
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    exited.add(pid)
                    continue
                registered.add(pid)
                fds[fd] = pid
                poller.register(fd, select.POLLIN)
            if any(pid in exited for _, pid in pending):
                continue
            for fd, _ in poller.poll(1000):
                exited.add(fds.pop(fd))
                poller.unregister(fd)
                os.close(fd)
    finally:
        for fd in fds:
            os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--markers", nargs="+", required=True)
    parser.add_argument("--pids", nargs="+", type=int, required=True)
    args = parser.parse_args()
    wait(args.directory.resolve(strict=True), args.markers, args.pids)
