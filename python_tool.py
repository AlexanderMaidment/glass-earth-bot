# Adapted in part from nostreambot (commit 2ceefed), metaculus_bot/research/agentic/python_tool.py.
# Copyright (c) 2026 No-Stream. MIT License: see third_party/nostreambot/LICENSE.
"""
The research loop's Python tool: code the model writes, run in a sandbox. Off by default.

The shadow research loop (A1) may let the model run short Python programs, to compute from the data
it found. That code is not trusted. It runs only where every layer below is in place and a probe has
shown it. Everywhere else the tool is off and says why:
1. the switch GLASS_EARTH_SHADOW_PYTHON must be on (default off);
2. the runner must be Linux with passwordless sudo, as GitHub's ubuntu-latest is. On Windows and
   macOS the tool is off;
3. every program the sandbox uses must be there, and a probe run inside the sandbox must pass every
   check (sandbox_status, check_probe).

The layers (sandbox_argv) use only what the runner has: sudo, coreutils timeout, util-linux unshare,
mount, prlimit and setpriv, and the system python3. Nothing is installed.
- No environment. sudo is started with PATH and LANG only and resets its environment in any case,
  and env -i gives the code HOME, LANG and PATH and nothing else. No key or token reaches it.
- Its own PID, mount, network, IPC and UTS namespaces. The code sees only its own processes. Its
  network holds one loopback interface, which is down, so it can reach nothing at all.
- An empty working folder: a new tmpfs at /tmp, gone when the namespace ends. Empty tmpfs mounts
  also hide /home, /root, /run, /mnt, /media, /srv, /opt, /var/tmp, /dev/shm and /dev/mqueue,
  where a runner keeps its checkout, its tools and its files.
- The root file system is read-only in the sandbox (a bind remount in its own mount namespace), so
  the code can leave no file behind, even in a folder that anyone may write to.
- The user nobody (65534), with no groups, no capabilities and no new privileges, so sudo and
  set-user-ID programs give it nothing.
- Limits (e): 30 s of wall clock (timeout -s KILL), 20 s of CPU, 512 MiB of address space, 16
  processes, 16 MiB a file, 64 open files and 32 MiB of working folder.
- The code goes in on stdin, never on a command line. The system python3 runs it with -I -S, so it
  has the standard library only.
- The output is read up to a cap, scrubbed of secrets and key-like strings
  (comments.without_key_like_strings), then clipped to its first 6,000 and last 2,000 characters (e).

The namespace's first process (PID 1) is the root shell that set the sandbox up, not the code: the
shell runs the code as a child and waits for it. The code cannot signal that shell. When timeout
kills unshare, the shell dies with it (unshare --kill-child), and that ends every process in the
namespace; so does the shell's own exit after a normal run, so the code leaves nothing running. If
the code were PID 1 (an exec in the shell), it could leave timeout's process group with setsid,
clear its own parent-death signal and sleep on past the wall limit. dash, Ubuntu's /bin/sh, runs
the last command of sh -c with an exec, so the run is followed by `exit $?` and is never last.

Not covered: there is no system-call filter (seccomp), the rest of the file system (/usr, /etc,
/sys) stays readable, and the kernel is shared with the runner.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, ContextManager, Iterator, Mapping, Sequence

import comments

logger = logging.getLogger(__name__)

SWITCH_ENV = "GLASS_EARTH_SHADOW_PYTHON"
OFF_TEXT = "Python is off on this runner."
HIDDEN_FOLDERS = ("/home", "/root", "/run", "/mnt", "/media", "/srv", "/opt", "/var/tmp", "/dev/shm", "/dev/mqueue")
TOOL_NAME = "run_python"

# The user and the group the code runs as: nobody and nogroup (rule: the Linux convention).
NOBODY = 65534
# The environment sudo is started with. sudo resets it in any case, and env -i
# gives the code CODE_ENVIRONMENT only, so no secret of the parent goes in.
SPAWN_ENVIRONMENT = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"}
CODE_ENVIRONMENT = ("PATH=/usr/bin:/bin", "LANG=C.UTF-8", "HOME=/tmp")
SANDBOX_PYTHON = "/usr/bin/python3"
# Every program the sandbox runs (sandbox_status, step 3).
REQUIRED_PROGRAMS = ("sudo", "timeout", "unshare", "mount", "prlimit", "setpriv", "env", "/bin/sh", SANDBOX_PYTHON)
# Each hidden folder gets an empty tmpfs of this size, owned by root (e).
HIDDEN_TMPFS_BYTES = 2**20
# The sandbox's own exit code when a mount or the cd failed: the code did not run.
HIDE_FAILED_EXIT = 97
# Exit codes of a run stopped at a time limit (rule): 124 is timeout's own, 137 is
# 128 + SIGKILL as a shell reports it, and -9 is a SIGKILL as Python reports it.
TIMEOUT_EXITS = frozenset({124, 137, -9})
# The parent waits this much longer than the wall limit before it stops waiting (e).
WAIT_MARGIN_S = 5.0
# How long the parent then waits for the process it killed (e).
KILL_WAIT_S = 5.0
# How long `sudo -n true` may take in the status check (e).
SUDO_CHECK_S = 10.0
# Sandboxes at once in one loop job (e). RLIMIT_NPROC counts every process of
# nobody, across sandboxes, so the gate keeps them few.
GATE_SIZE = 2
# Bytes read from the sandbox at a time (e).
READ_CHUNK_BYTES = 65536
PROBE_MARKER = "glass-earth-probe "
# What check_probe checks, in order. The first that fails turns the tool off.
PROBE_CHECKS = (
    "identity",
    "environment",
    "interfaces",
    "network",
    "hidden folders",
    "read-only root",
    "working folder",
    "processes",
    "limits",
    "privileges",
)


class PythonSettingError(ValueError):
    """GLASS_EARTH_SHADOW_PYTHON has a value the shadow cannot use, so the job stops."""


@dataclass(frozen=True)
class SandboxLimits:
    """What one run may use. Every default is an estimate (e)."""

    wall_s: float = 30.0
    cpu_s: int = 20
    address_space_bytes: int = 512 * 2**20
    processes: int = 16
    file_bytes: int = 16 * 2**20
    open_files: int = 64
    tmpfs_bytes: int = 32 * 2**20
    output_chars: int = 8000  # the first 6,000 and the last 2,000

    def __post_init__(self) -> None:
        wall = self.wall_s
        if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not 0 < wall <= 3600:
            raise ValueError(f"wall_s must be above 0 and at most 3600 seconds, not {wall!r}")
        for name in ("cpu_s", "address_space_bytes", "processes", "file_bytes", "open_files", "tmpfs_bytes",
                     "output_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, not {value!r}")


@dataclass(frozen=True)
class SandboxStatus:
    """Whether the tool is on, and why: a short reason with no secret and no output in it."""

    on: bool
    why: str


@dataclass(frozen=True)
class PythonRun:
    """One run's result for the model: its text, and its kind: ok, error, timeout or off."""

    text: str
    ok: bool
    kind: str


def switch_from_env(environ: Mapping[str, str]) -> bool:
    """GLASS_EARTH_SHADOW_PYTHON: on or true turns it on; unset, empty, off or false leave it off."""
    raw = environ.get(SWITCH_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return False
    text = raw.strip().lower()
    if text in ("on", "true"):
        return True
    if text in ("off", "false"):
        return False
    raise PythonSettingError(f"{SWITCH_ENV} must be on or off, but it is {raw!r}. Leave it unset for off.")


def make_gate() -> asyncio.Semaphore:
    """The one gate a loop job shares between all its Python runs (GATE_SIZE at once)."""
    return asyncio.Semaphore(GATE_SIZE)


def _seconds(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def sandbox_argv(limits: SandboxLimits = SandboxLimits()) -> list[str]:
    """
    The command that runs one program in the sandbox. The program goes on stdin. Every value in the
    shell script comes from this module and the limits, never from the model.
    """
    hide = " ".join(HIDDEN_FOLDERS)
    run_code = [
        "prlimit",
        f"--as={limits.address_space_bytes}",
        f"--cpu={limits.cpu_s}",
        f"--nproc={limits.processes}",
        f"--fsize={limits.file_bytes}",
        f"--nofile={limits.open_files}",
        "--",
        "setpriv",
        f"--reuid={NOBODY}",
        f"--regid={NOBODY}",
        "--clear-groups",
        "--no-new-privs",
        "--inh-caps=-all",
        "--bounding-set=-all",
        "--",
        "env",
        "-i",
        *CODE_ENVIRONMENT,
        SANDBOX_PYTHON,
        "-I",
        "-S",
        "-",
    ]
    # mount -n writes no mount table, so nothing appears in the hidden /run. The
    # remount changes only this mount namespace's copy of / (unshare makes its
    # mounts private), never the runner's. The run is not the last command (dash
    # would exec it in place): the shell stays PID 1, waits for it and exits with
    # its code (module docstring).
    script = "; ".join(
        [
            f"mount -n -o remount,bind,ro / || exit {HIDE_FAILED_EXIT}",
            f'for d in {hide}; do if [ -d "$d" ]; then '
            f'mount -n -t tmpfs -o size={HIDDEN_TMPFS_BYTES},mode=0755 none "$d" || exit {HIDE_FAILED_EXIT}; fi; done',
            f"mount -n -t tmpfs -o size={limits.tmpfs_bytes},mode=0700,uid={NOBODY},gid={NOBODY} none /tmp "
            f"|| exit {HIDE_FAILED_EXIT}",
            f"cd /tmp || exit {HIDE_FAILED_EXIT}",
            " ".join(run_code),
            "exit $?",
        ]
    )
    return [
        "sudo",
        "-n",
        "timeout",
        "-s",
        "KILL",
        _seconds(limits.wall_s),
        "unshare",
        "--kill-child=SIGKILL",
        "--fork",
        "--pid",
        "--mount-proc",
        "--net",
        "--mount",
        "--ipc",
        "--uts",
        "--",
        "/bin/sh",
        "-c",
        script,
    ]


# The probe runs in the sandbox under the system python3 (3.8 or later). It only
# reads, and prints one line: PROBE_MARKER and a JSON report.
_PROBE_TEMPLATE = """\
import json
import os
import socket

MARKER = __MARKER__
HIDDEN = __HIDDEN__
PORT = __PORT__
PARENT = __PARENT__
report = {"parent_pid": PARENT}


def attempt(name, read):
    try:
        report[name] = read()
    except Exception as error:
        report[name] = "error: " + type(error).__name__


def identity():
    return {"uid": os.getuid(), "gid": os.getgid(), "euid": os.geteuid(), "egid": os.getegid(),
            "groups": sorted(os.getgroups())}


def listener_reached():
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return False
    try:
        probe.settimeout(2)
        probe.connect(("127.0.0.1", PORT))
    except OSError:
        return False
    finally:
        probe.close()
    return True


def hidden():
    seen = {}
    for folder in HIDDEN:
        try:
            seen[folder] = sorted(os.listdir(folder))
        except FileNotFoundError:
            seen[folder] = None
        except OSError as error:
            seen[folder] = "error: " + type(error).__name__
    return seen


def limits():
    import resource

    names = {"as": "RLIMIT_AS", "cpu": "RLIMIT_CPU", "nproc": "RLIMIT_NPROC", "fsize": "RLIMIT_FSIZE",
             "nofile": "RLIMIT_NOFILE"}
    return {key: list(resource.getrlimit(getattr(resource, name))) for key, name in names.items()}


def privileges():
    kept = {}
    with open("/proc/self/status") as lines:
        for line in lines:
            key, _, value = line.partition(":")
            if key in ("NoNewPrivs", "CapEff", "CapPrm"):
                kept[key] = value.strip()
    return kept


attempt("identity", identity)
attempt("env_keys", lambda: sorted(os.environ))
attempt("interfaces", lambda: [list(pair) for pair in socket.if_nameindex()])
attempt("listener_reached", listener_reached)
attempt("hidden", hidden)
attempt("root_read_only", lambda: bool(os.statvfs("/").f_flag & os.ST_RDONLY))
attempt("cwd_entries", lambda: sorted(os.listdir(".")))
attempt("proc_pids", lambda: sorted((entry for entry in os.listdir("/proc") if entry.isdigit()), key=int))
attempt("limits", limits)
attempt("status", privileges)
print(MARKER + json.dumps(report, sort_keys=True), flush=True)
"""


def probe_code(listener_port: int, parent_pid: int) -> str:
    """The probe's source: it reports what the sandbox lets it see, for check_probe."""
    return (
        _PROBE_TEMPLATE.replace("__MARKER__", json.dumps(PROBE_MARKER))
        .replace("__HIDDEN__", json.dumps(list(HIDDEN_FOLDERS)))
        .replace("__PORT__", str(int(listener_port)))
        .replace("__PARENT__", str(int(parent_pid)))
    )


def _all_hidden(seen: Any) -> bool:
    """Every hidden folder is in the report, and each is empty ([]) or absent (None)."""
    return (
        isinstance(seen, Mapping)
        and set(seen) == set(HIDDEN_FOLDERS)
        and all(entries is None or entries == [] for entries in seen.values())
    )


def _own_processes_only(pids: Any, parent_pid: Any) -> bool:
    """One to three processes, so a PID namespace of its own, and the parent's pid not among them."""
    return (
        isinstance(pids, list)
        and 1 <= len(pids) <= 3
        and all(isinstance(pid, str) and pid.isdigit() for pid in pids)
        and isinstance(parent_pid, int)
        and not isinstance(parent_pid, bool)
        and str(parent_pid) not in pids
    )


def _no_privileges(status: Any) -> bool:
    return status["NoNewPrivs"] == "1" and int(status["CapEff"], 16) == 0 and int(status["CapPrm"], 16) == 0


def check_probe(report: Mapping[str, Any], limits: SandboxLimits) -> str | None:
    """The first check in PROBE_CHECKS that the probe's report fails, or None when it passes them all."""
    if not isinstance(report, Mapping):
        return PROBE_CHECKS[0]
    wanted_limits = {
        "as": [limits.address_space_bytes] * 2,
        "cpu": [limits.cpu_s] * 2,
        "nproc": [limits.processes] * 2,
        "fsize": [limits.file_bytes] * 2,
        "nofile": [limits.open_files] * 2,
    }
    nobody = {"uid": NOBODY, "gid": NOBODY, "euid": NOBODY, "egid": NOBODY, "groups": []}
    checks: dict[str, Callable[[], bool]] = {
        "identity": lambda: report["identity"] == nobody,
        "environment": lambda: report["env_keys"] == ["HOME", "LANG", "PATH"],
        "interfaces": lambda: report["interfaces"] == [[1, "lo"]],
        "network": lambda: report["listener_reached"] is False,
        "hidden folders": lambda: _all_hidden(report["hidden"]),
        "read-only root": lambda: report["root_read_only"] is True,
        "working folder": lambda: report["cwd_entries"] == [],
        "processes": lambda: _own_processes_only(report["proc_pids"], report["parent_pid"]),
        "limits": lambda: report["limits"] == wanted_limits,
        "privileges": lambda: _no_privileges(report["status"]),
    }
    for name in PROBE_CHECKS:
        try:
            passed = checks[name]()
        except (KeyError, TypeError, ValueError, AttributeError):
            passed = False
        if passed is not True:
            return name
    return None


@contextlib.contextmanager
def _loopback_listener() -> Iterator[int]:
    """A listener on the parent's loopback for the probe to fail to reach. It accepts nothing."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        yield listener.getsockname()[1]
    finally:
        listener.close()


def _report_from_output(output: bytes | str | None) -> dict[str, Any] | None:
    """The probe's report: the JSON on the last line that starts with PROBE_MARKER."""
    text = output.decode("utf-8", errors="replace") if isinstance(output, bytes) else (output or "")
    for line in reversed(text.splitlines()):
        if line.startswith(PROBE_MARKER):
            try:
                report = json.loads(line[len(PROBE_MARKER):])
            except ValueError:
                return None
            return report if isinstance(report, dict) else None
    return None


def _off(why: str) -> SandboxStatus:
    logger.info("Python tool: off (%s).", why)
    return SandboxStatus(on=False, why=why)


def sandbox_status(
    *,
    switch: bool,
    platform: str = sys.platform,
    run: Callable[..., Any] = subprocess.run,
    limits: SandboxLimits = SandboxLimits(),
    which: Callable[..., str | None] = shutil.which,
    listen: Callable[[], ContextManager[int]] = _loopback_listener,
) -> SandboxStatus:
    """
    Whether the Python tool is on for this runner. The steps run in order and the first that fails
    turns it off, with the reason:
    1. the switch is on; 2. the platform is Linux; 3. every program the sandbox runs is found;
    4. `sudo -n true` exits 0; 5. a loopback listener opens in the parent; 6. the probe runs in the
    sandbox and prints its report; 7. the report passes check_probe.
    Called once a job, before the loop starts: steps 4 and 6 run processes and can take seconds.
    """
    if not switch:
        return _off(f"the switch {SWITCH_ENV} is off, the default")
    if not platform.startswith("linux"):
        return _off(f"the sandbox needs Linux, and this runner is {platform}")
    missing = [name for name in REQUIRED_PROGRAMS if not which(name, path=SPAWN_ENVIRONMENT["PATH"])]
    if missing:
        return _off("missing on this runner: " + ", ".join(missing))
    # A new session has no terminal, so sudo never puts the sandbox on a pseudo-terminal.
    common = {"env": dict(SPAWN_ENVIRONMENT), "cwd": "/", "start_new_session": True, "check": False}
    try:
        sudo = run(
            ["sudo", "-n", "true"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=SUDO_CHECK_S,
            **common,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return _off(f"sudo -n true did not run ({type(error).__name__})")
    if sudo.returncode != 0:
        return _off("sudo needs a password on this runner: sudo -n true failed")
    with contextlib.ExitStack() as stack:
        try:
            port = stack.enter_context(listen())
        except OSError as error:
            return _off(f"no loopback listener could be opened for the probe ({type(error).__name__})")
        try:
            done = run(
                sandbox_argv(limits),
                input=probe_code(port, os.getpid()).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=limits.wall_s + WAIT_MARGIN_S,
                **common,
            )
        except (OSError, subprocess.SubprocessError) as error:
            return _off(f"the sandbox probe did not finish ({type(error).__name__})")
    report = _report_from_output(done.stdout)
    if report is None:
        return _off(f"the sandbox probe printed no report (exit code {done.returncode})")
    failed = check_probe(report, limits)
    if failed is not None:
        return _off(f"the sandbox probe failed its {failed} check")
    logger.info("Python tool: on (the sandbox probe passed every check).")
    return SandboxStatus(on=True, why="the sandbox probe passed every check")


def clip_output(text: str, limit: int) -> str:
    """
    The text if it fits the limit. Otherwise its first three quarters of the limit and its last
    quarter (6,000 and 2,000 characters at the default 8,000), with a line saying how much was cut.
    """
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut} characters cut ...]\n{text[len(text) - tail:]}"


class _KeptOutput:
    """The first and the last bytes of a stream, never more than head + tail bytes of it."""

    def __init__(self, head: int, tail: int) -> None:
        self.head_room = head
        self.tail_room = tail
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, chunk: bytes) -> None:
        room = self.head_room - len(self.head)
        if room > 0:
            self.head.extend(chunk[:room])
            chunk = chunk[room:]
        if chunk:
            self.tail.extend(chunk)
            over = len(self.tail) - self.tail_room
            if over > 0:
                del self.tail[:over]
                self.dropped += over

    def text(self) -> str:
        if not self.dropped:
            return bytes(self.head + self.tail).decode("utf-8", errors="replace")
        head = self.head.decode("utf-8", errors="replace")
        tail = self.tail.decode("utf-8", errors="replace")
        return f"{head}\n[... {self.dropped} bytes not kept ...]\n{tail}"


def _cleaned(text: str, secrets: Sequence[str], limit: int) -> str:
    """The output scrubbed of every secret given or in the environment and of key-like strings, then clipped."""
    hide = {
        value
        for value in (*secrets, *comments.known_secrets())
        if isinstance(value, str) and len(value.strip()) >= comments.SECRET_MIN_CHARACTERS
    }
    text, _ = comments.without_key_like_strings(text, sorted(hide, key=len, reverse=True))
    return clip_output(text, limit)


def _with_note(output: str, note: str) -> str:
    return f"{output}\n{note}" if output else note


def _kill(process: Any) -> None:
    # Inside sudo the process may be root's, so the kill can be refused: then
    # timeout -s KILL inside the sandbox is the limit that holds.
    with contextlib.suppress(OSError):
        process.kill()


async def _stop(process: Any) -> None:
    _kill(process)
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), KILL_WAIT_S)


async def _exchange(process: Any, code: bytes, kept: _KeptOutput) -> int:
    """Write the code to the sandbox's stdin and read its output to the end; the exit code."""

    async def feed() -> None:
        try:
            process.stdin.write(code)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the sandbox stopped before it read the code; its output says why
        finally:
            process.stdin.close()

    async def collect() -> int:
        while True:
            chunk = await process.stdout.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            kept.add(chunk)
        return await process.wait()

    _, returncode = await asyncio.gather(feed(), collect())
    return returncode


async def _run_in_sandbox(
    code: str, limits: SandboxLimits, secrets: Sequence[str], spawn: Callable[..., Awaitable[Any]]
) -> PythonRun:
    loop = asyncio.get_running_loop()
    started = loop.time()
    process = await spawn(
        *sandbox_argv(limits),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(SPAWN_ENVIRONMENT),
        cwd="/",
        start_new_session=True,
    )
    kept = _KeptOutput(head=3 * limits.output_chars, tail=limits.output_chars)
    try:
        returncode: int | None = await asyncio.wait_for(
            _exchange(process, code.encode("utf-8"), kept), limits.wall_s + WAIT_MARGIN_S
        )
    except asyncio.TimeoutError:
        returncode = None
        await _stop(process)
    except BaseException:
        _kill(process)
        raise
    output = _cleaned(kept.text(), secrets, limits.output_chars)
    if kept.dropped:
        output = _with_note(output, "[The output was long: only its start and its end are shown.]")
    if returncode is None or returncode in TIMEOUT_EXITS:
        logger.warning("Python tool: a run was stopped at a time limit after %.1f s.", loop.time() - started)
        note = (
            f"[Python was stopped at a time limit: {_seconds(limits.wall_s)} s of wall clock "
            f"or {limits.cpu_s} s of CPU.]"
        )
        return PythonRun(text=_with_note(output, note), ok=False, kind="timeout")
    if returncode == HIDE_FAILED_EXIT:
        logger.warning("Python tool: the sandbox could not be set up (a mount failed), so the code did not run.")
        return PythonRun(
            text=_with_note(output, "[The sandbox could not be set up, so the code did not run.]"),
            ok=False,
            kind="error",
        )
    if returncode != 0:
        return PythonRun(text=_with_note(output, f"[Python exited with code {returncode}.]"), ok=False, kind="error")
    return PythonRun(text=output or "(no output)", ok=True, kind="ok")


async def run_python(
    code: str,
    status: SandboxStatus,
    *,
    limits: SandboxLimits = SandboxLimits(),
    secrets: Sequence[str] = (),
    spawn: Callable[..., Awaitable[Any]] = asyncio.create_subprocess_exec,
    gate: asyncio.Semaphore | None = None,
) -> PythonRun:
    """
    Run one program in the sandbox and give its output, scrubbed and clipped. When the tool is off it
    starts no process and says why. It never raises for the code's sake (only a cancel goes on), so a
    failed run is a result the model reads, never a failed question.
    """
    if not status.on:
        return PythonRun(text=f"{OFF_TEXT} Why: {status.why}.", ok=False, kind="off")
    if not isinstance(code, str):
        return PythonRun(text="The code must be text.", ok=False, kind="error")
    async with (gate if gate is not None else contextlib.nullcontext()):
        try:
            return await _run_in_sandbox(code, limits, secrets, spawn)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("Python tool: the sandbox failed (%s).", type(error).__name__)
            return PythonRun(text=f"Python could not run ({type(error).__name__}).", ok=False, kind="error")


def tool_schema(limits: SandboxLimits = SandboxLimits()) -> dict[str, Any]:
    """The run_python tool as the model is offered it (function-calling form), only while the tool is on."""
    description = (
        "Run a short Python 3 program and read what it prints. Use it to compute from data you have found: "
        "sums, rates, trends, base rates, dates and distributions. It has the standard library only (for "
        "example math, statistics, datetime, json, csv, decimal, fractions, random and itertools): no other "
        "packages, no network and no files from outside, so put the numbers in the code. It starts in an "
        f"empty folder and is stopped after {_seconds(limits.wall_s)} seconds, with at most "
        f"{limits.address_space_bytes // 2**20} MiB of memory. Only printed text comes back, at most "
        f"{limits.output_chars} characters of it."
    )
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "The whole program. Print every result you need."}
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
