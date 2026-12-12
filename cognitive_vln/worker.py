import json
import os
import select
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic
from uuid import uuid4

from .io import append_jsonl


class WorkerUnavailable(RuntimeError):
    """The worker's transport ended or could no longer exchange JSON."""


class ModelWorker:
    def __init__(self, python, kind, path, log, timeout=120, *, startup_timeout=None):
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
            startup = max(timeout, 180) if startup_timeout is None else startup_timeout
            self.meta = self._read(monotonic() + startup)["meta"]
        except TimeoutError as error:
            self.close()
            raise TimeoutError(f"{kind} did not report ready within {startup}s, see {log}") from error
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


class ResidentLabelWorker:
    """Own one offline Qwen process across discovery, SAM and local review.

    Stage leases do not own the subprocess. The enclosing mapping run owns it
    and releases it on success, early return or error. An explicitly different
    review checkpoint replaces the old process, never co-loads two Qwens.
    """
    def __init__(self, audit_path, *, factory=None):
        self.audit_path = Path(audit_path)
        self.factory = factory or ModelWorker
        self.session = uuid4().hex
        self._stack = ExitStack()
        self._worker = self._key = self._log = None

    def _record(self, event, **details):
        append_jsonl(self.audit_path, {"session": self.session, "event": event,
            "model": self._key[2] if self._key else None,
            "pid": getattr(getattr(self._worker, "process", None), "pid", None), **details})

    @contextmanager
    def acquire(self, python, kind, path, log, timeout=120):
        if kind != "instance-label":
            raise ValueError("resident worker is only for offline Qwen labeling")
        key = (str(python), kind, str(Path(path).resolve()), timeout)
        log = Path(log)
        if self._worker is not None and self._key != key:
            self.close(reason="different_review_model_or_worker_settings")
        if self._worker is None:
            started = monotonic()
            self._worker = self._stack.enter_context(self.factory(python, kind, path, log, timeout=timeout))
            self._key, self._log = key, log
            self._record("load", stage_log=str(log), load_seconds=monotonic()-started)
            print(f"Qwen resident worker loaded: {Path(path).name}", flush=True)
        else:
            self._record("reuse", stage_log=str(log), worker_log=str(self._log))
            if log != self._log:
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"Reusing resident Qwen process; stderr: {self._log.resolve()}\n")
            print(f"Qwen resident worker reused: {Path(path).name}", flush=True)
        yield self._worker

    def prepare_for_sam(self):
        """Return unused allocator blocks to CUDA without moving any weights."""
        if self._worker is None:
            return
        memory = self._worker.call({"control": "release_cuda_cache"})
        if memory.get("control") != "release_cuda_cache":
            raise RuntimeError("resident Qwen did not acknowledge CUDA cache release")
        self._record("ready_for_sam", memory=memory)
        print(f"Qwen stays in CUDA for SAM: {memory.get('allocated_mib')} MiB allocated, "
              f"{memory.get('free_mib')} MiB free", flush=True)

    def close(self, *, reason="mapping_finished"):
        if self._worker is not None:
            try:
                self._stack.close()
            finally:
                try:
                    self._record("unload", reason=reason)
                finally:
                    self._worker = self._key = self._log = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        self.close(reason="mapping_error" if exc_type else "mapping_finished")
