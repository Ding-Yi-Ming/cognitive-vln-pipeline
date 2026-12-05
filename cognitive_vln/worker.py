import json
import os
import select
import subprocess
from pathlib import Path
from time import monotonic


class WorkerUnavailable(RuntimeError):
    """The worker's transport ended or could no longer exchange JSON."""


class ModelWorker:
    def __init__(self, python, kind, path, log, timeout=120):
        self.timeout = timeout
        self._output = bytearray()
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as errors:
            self.process = subprocess.Popen(
                [str(python), "-u", "-m", "cognitive_vln.model_worker", kind, str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            self.meta = self._read(monotonic() + max(timeout, 180))["meta"]
        except BaseException:
            self.close()
            raise

    def _read(self, deadline):
        stdout = self.process.stdout
        try:
            while (newline := self._output.find(b"\n")) < 0:
                remaining = deadline - monotonic()
                if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                    raise TimeoutError("local model exceeded response timeout")
                chunk = os.read(stdout.fileno(), 65536)
                if not chunk:
                    raise WorkerUnavailable("model subprocess exited; see its log")
                self._output.extend(chunk)
            line = self._output[:newline]
            del self._output[:newline+1]
            result = json.loads(line)
        except (OSError, ValueError) as error:
            if isinstance(error, TimeoutError):
                raise
            raise WorkerUnavailable("could not read a complete JSON reply from the model") from error
        if not isinstance(result, dict):
            raise WorkerUnavailable("model subprocess returned an invalid JSON reply")
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def call(self, request):
        stdin = self.process.stdin
        if stdin.closed or self.process.poll() is not None:
            raise WorkerUnavailable("model subprocess is unavailable; see its log")
        payload = memoryview((json.dumps(request) + "\n").encode())
        deadline = monotonic() + self.timeout
        try:
            while payload:
                remaining = deadline - monotonic()
                if remaining <= 0 or not select.select([], [stdin], [], remaining)[1]:
                    raise TimeoutError("local model did not accept its request before the timeout")
                written = os.write(stdin.fileno(), payload)
                payload = payload[written:]
            return self._read(deadline)
        except (TimeoutError, WorkerUnavailable):
            self.close()
            raise
        except OSError as error:
            self.close()
            raise WorkerUnavailable("could not send request to the model subprocess") from error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
