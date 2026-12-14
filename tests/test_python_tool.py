"""
The research loop's Python tool (python_tool.py): code the model writes runs
only in a Linux sandbox that a probe has checked, and the tool is off
everywhere else and says why. Each safety property has its own test:
- an empty environment: no key or token of the parent reaches the code;
- an empty working folder, gone after the run;
- a read-only root: no file written outside that folder;
- no network;
- a time limit and a memory limit;
- off, with the reason, where the runner cannot enforce all of these.

Most tests run on every platform, with fake processes on a virtual clock
(tests/virtual_time.py), so no test waits on the real clock or depends on the
time of day. The tests named test_linux_* run the real sandbox, quick code
only, and skip elsewhere with "needs Linux and passwordless sudo" (on
Windows, for one); GitHub's ubuntu-latest runs them. Every key, token, report
and output here is SYNTHETIC, and nothing reaches the network.
"""

from __future__ import annotations

import support  # noqa: F401  (first: no test may open a network connection)

import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import comments
import python_tool
from python_tool import (
    HIDDEN_FOLDERS,
    OFF_TEXT,
    PROBE_CHECKS,
    PROBE_MARKER,
    SANDBOX_PYTHON,
    SPAWN_ENVIRONMENT,
    SWITCH_ENV,
    PythonRun,
    PythonSettingError,
    SandboxLimits,
    SandboxStatus,
    check_probe,
    clip_output,
    make_gate,
    probe_code,
    run_python,
    sandbox_argv,
    sandbox_status,
    switch_from_env,
    tool_schema,
)
from virtual_time import run_virtual

REPO = Path(__file__).resolve().parent.parent
ON = SandboxStatus(on=True, why="SYNTHETIC: on, for a test with fake processes")
OFF = SandboxStatus(on=False, why="SYNTHETIC: off for this test")
# nostreambot's LICENSE at commit 2ceefed, with LF line endings (calculated, 8 Dec 2026).
LICENCE_SHA256 = "7b61ee86cec339e29cd46bf1ef98d4fa9b554e5fecdeab08cd49743bbd8e5f3c"


############################ FAKES ############################


def all_found(name: str, path: str | None = None) -> str:
    """Stands in for shutil.which on a runner that has every program."""
    return name if name.startswith("/") else f"/usr/bin/{name}"


def listening(port: int = 43210):
    """Stands in for the parent's loopback listener: a port, and no socket."""
    return lambda: contextlib.nullcontext(port)


def good_report(limits: SandboxLimits = SandboxLimits(), parent_pid: int | None = None) -> dict:
    """What the probe prints in a sandbox where every layer holds (SYNTHETIC)."""
    hidden: dict = {folder: [] for folder in HIDDEN_FOLDERS}
    hidden["/media"] = None  # a folder this runner does not have
    return {
        "parent_pid": os.getpid() if parent_pid is None else parent_pid,
        "identity": {"uid": 65534, "gid": 65534, "euid": 65534, "egid": 65534, "groups": []},
        "env_keys": ["HOME", "LANG", "PATH"],
        "interfaces": [[1, "lo"]],
        "listener_reached": False,
        "hidden": hidden,
        "root_read_only": True,
        "cwd_entries": [],
        "proc_pids": ["1", "12"],
        "limits": {
            "as": [limits.address_space_bytes] * 2,
            "cpu": [limits.cpu_s] * 2,
            "nproc": [limits.processes] * 2,
            "fsize": [limits.file_bytes] * 2,
            "nofile": [limits.open_files] * 2,
        },
        "status": {"NoNewPrivs": "1", "CapEff": "0000000000000000", "CapPrm": "0000000000000000"},
    }


def _set(path: tuple, value):
    def breaker(report: dict) -> None:
        target = report
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return breaker


# Ways to break each probe check, so each check is shown to turn the tool off.
BREAKERS = {
    "identity": [
        _set(("identity", "uid"), 1001),
        _set(("identity", "groups"), [27]),
        _set(("identity",), "error: AttributeError"),
    ],
    "environment": [_set(("env_keys",), ["HOME", "LANG", "OPENROUTER_API_KEY", "PATH"])],
    "interfaces": [_set(("interfaces",), [[1, "lo"], [2, "eth0"]])],
    "network": [_set(("listener_reached",), True), _set(("listener_reached",), "error: OSError")],
    "hidden folders": [
        _set(("hidden", "/home"), ["runner"]),
        _set(("hidden", "/root"), "error: PermissionError"),
        lambda report: report["hidden"].pop("/opt"),
    ],
    "read-only root": [
        _set(("root_read_only",), False),
        _set(("root_read_only",), "error: AttributeError"),
        lambda report: report.pop("root_read_only"),
    ],
    "working folder": [_set(("cwd_entries",), ["left-over.txt"])],
    "processes": [
        _set(("proc_pids",), [str(pid) for pid in range(1, 120)]),
        lambda report: report["proc_pids"].append(str(report["parent_pid"])),
        _set(("proc_pids",), []),
    ],
    "limits": [
        _set(("limits", "as"), [-1, -1]),
        _set(("limits", "cpu"), [20, -1]),
        lambda report: report["limits"].pop("nofile"),
    ],
    "privileges": [
        _set(("status", "NoNewPrivs"), "0"),
        _set(("status", "CapEff"), "000001ffffffffff"),
        _set(("status", "CapPrm"), "0000000000200000"),
    ],
}


class FakeRun:
    """Stands in for subprocess.run: `sudo -n true`, then the probe. It records every call."""

    def __init__(self, report=None, *, sudo_code=0, sudo_error=None, probe_output=None, probe_error=None):
        self.report = report
        self.sudo_code = sudo_code
        self.sudo_error = sudo_error
        self.probe_output = probe_output
        self.probe_error = probe_error
        self.calls: list = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if list(argv) == ["sudo", "-n", "true"]:
            if self.sudo_error is not None:
                raise self.sudo_error
            return subprocess.CompletedProcess(argv, self.sudo_code, stdout=b"")
        if self.probe_error is not None:
            raise self.probe_error
        output = self.probe_output
        if output is None:
            output = (PROBE_MARKER + json.dumps(self.report)).encode("utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout=output)


class FakeStdin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class FakeStdout:
    def __init__(self, process: "FakeProcess") -> None:
        self.process = process

    async def read(self, n: int = -1) -> bytes:
        if self.process.chunks:
            return self.process.chunks.pop(0)
        await self.process.hold()
        return b""


class FakeProcess:
    """A sandbox that prints SYNTHETIC output and exits, or hangs until it is killed."""

    def __init__(self, output: bytes = b"", returncode: int = 0, *, hang: bool = False, chunk: int = 65536):
        self.stdin = FakeStdin()
        self.stdout = FakeStdout(self)
        self.chunks = [output[start:start + chunk] for start in range(0, len(output), chunk)]
        self.final = returncode
        self.hang = hang
        self.killed = asyncio.Event()
        self.kill_calls = 0
        self.returncode = None

    async def hold(self) -> None:
        if self.hang:
            await self.killed.wait()

    def kill(self) -> None:
        self.kill_calls += 1
        self.killed.set()

    async def wait(self) -> int:
        await self.hold()
        self.returncode = -9 if self.hang else self.final
        return self.returncode


class FakeSpawn:
    """Stands in for asyncio.create_subprocess_exec. It records each call and starts no process."""

    def __init__(self, *processes: FakeProcess) -> None:
        self.processes = list(processes)
        self.calls: list = []

    async def __call__(self, *argv: str, **kwargs):
        self.calls.append((argv, kwargs))
        return self.processes.pop(0)


def never(*args, **kwargs):
    raise AssertionError("nothing may run or be looked up here")


async def never_spawn(*argv, **kwargs):
    raise AssertionError("an off tool must start no process")


############################ THE SWITCH AND THE STATUS ############################


class SwitchTests(unittest.TestCase):
    def test_switch_values(self):
        cases = [(None, False), ("", False), ("  ", False), ("off", False), ("false", False), ("OFF", False)]
        cases += [("on", True), ("true", True), (" On ", True), ("TRUE", True)]
        for raw, wanted in cases:
            with self.subTest(raw=raw):
                self.assertIs(switch_from_env({} if raw is None else {SWITCH_ENV: raw}), wanted)
        for bad in ("yes", "1", "enabled", "onn"):
            with self.subTest(bad=bad), self.assertRaises(PythonSettingError):
                switch_from_env({SWITCH_ENV: bad})


class StatusTests(unittest.TestCase):
    def status(self, **overrides) -> SandboxStatus:
        kwargs = dict(switch=True, platform="linux", run=FakeRun(good_report()), which=all_found, listen=listening())
        kwargs.update(overrides)
        return sandbox_status(**kwargs)

    def test_off_unless_switched_on(self):
        status = self.status(switch=False, run=never, which=never, listen=never)
        self.assertFalse(status.on)
        self.assertEqual(status.why, f"the switch {SWITCH_ENV} is off, the default")

    def test_off_on_windows(self):
        for platform in ("win32", "darwin", "cygwin"):
            with self.subTest(platform=platform):
                status = self.status(platform=platform, run=never, which=never, listen=never)
                self.assertFalse(status.on)
                self.assertEqual(status.why, f"the sandbox needs Linux, and this runner is {platform}")
        if sys.platform == "win32":
            # On this computer, with nothing faked: off before any step runs.
            self.assertFalse(sandbox_status(switch=True).on)

    def test_off_when_a_step_before_the_probe_fails(self):
        def missing(name, path=None):
            return None if name in ("setpriv", SANDBOX_PYTHON) else all_found(name)

        def refused_listener():
            raise OSError("SYNTHETIC: no listener")

        cases = {
            "a program is missing": (dict(which=missing), "missing on this runner: setpriv, /usr/bin/python3", 0),
            "sudo asks for a password": (
                dict(run=FakeRun(good_report(), sudo_code=1)),
                "sudo needs a password on this runner: sudo -n true failed",
                1,
            ),
            "sudo cannot run": (
                dict(run=FakeRun(good_report(), sudo_error=FileNotFoundError("SYNTHETIC"))),
                "sudo -n true did not run (FileNotFoundError)",
                1,
            ),
            "no listener": (
                dict(listen=refused_listener),
                "no loopback listener could be opened for the probe (OSError)",
                1,
            ),
            "the probe hangs": (
                dict(run=FakeRun(probe_error=subprocess.TimeoutExpired(["sudo"], 35))),
                "the sandbox probe did not finish (TimeoutExpired)",
                2,
            ),
            "the kill is refused": (
                dict(run=FakeRun(probe_error=PermissionError("SYNTHETIC"))),
                "the sandbox probe did not finish (PermissionError)",
                2,
            ),
            "no report": (
                dict(run=FakeRun(probe_output=b"mount: /home: SYNTHETIC failure\n")),
                "the sandbox probe printed no report (exit code 0)",
                2,
            ),
            "a garbled report": (
                dict(run=FakeRun(probe_output=(PROBE_MARKER + "{not json").encode())),
                "the sandbox probe printed no report (exit code 0)",
                2,
            ),
            "a report that is not an object": (
                dict(run=FakeRun(probe_output=(PROBE_MARKER + "[1, 2]").encode())),
                "the sandbox probe printed no report (exit code 0)",
                2,
            ),
        }
        for name, (overrides, why, runs) in cases.items():
            with self.subTest(name):
                overrides.setdefault("run", FakeRun(good_report()))
                status = self.status(**overrides)
                self.assertFalse(status.on)
                self.assertEqual(status.why, why)
                self.assertEqual(len(overrides["run"].calls), runs)

    def test_off_when_any_probe_check_fails(self):
        self.assertEqual(set(BREAKERS), set(PROBE_CHECKS), "every probe check has its cases here")
        for name in PROBE_CHECKS:
            for case, breaker in enumerate(BREAKERS[name]):
                with self.subTest(check=name, case=case):
                    report = good_report()
                    breaker(report)
                    self.assertEqual(check_probe(report, SandboxLimits()), name)
                    status = self.status(run=FakeRun(report))
                    self.assertFalse(status.on)
                    self.assertEqual(status.why, f"the sandbox probe failed its {name} check")
        self.assertEqual(check_probe("not a report", SandboxLimits()), "identity")  # type: ignore[arg-type]

    def test_good_probe_report_turns_it_on(self):
        limits = SandboxLimits(wall_s=12)
        fake = FakeRun(good_report(limits))
        status = self.status(run=fake, limits=limits, listen=listening(43210))
        self.assertEqual(status, SandboxStatus(on=True, why="the sandbox probe passed every check"))
        self.assertIsNone(check_probe(good_report(limits), limits))
        # The report is held to the limits asked for.
        self.assertEqual(check_probe(good_report(limits), SandboxLimits(cpu_s=5)), "limits")
        (sudo_argv, sudo_kwargs), (probe_argv, probe_kwargs) = fake.calls
        self.assertEqual(sudo_argv, ["sudo", "-n", "true"])
        self.assertEqual(probe_argv, sandbox_argv(limits))
        self.assertEqual(probe_kwargs["input"].decode("utf-8"), probe_code(43210, os.getpid()))
        self.assertEqual(probe_kwargs["timeout"], 12 + python_tool.WAIT_MARGIN_S)
        for kwargs in (sudo_kwargs, probe_kwargs):
            self.assertEqual(kwargs["env"], SPAWN_ENVIRONMENT)
            self.assertEqual(kwargs["cwd"], "/")
            self.assertIs(kwargs["start_new_session"], True)

    def test_probe_code_reports_on_any_computer_and_fails_outside_the_sandbox(self):
        # The probe run here, in this process and outside any sandbox, with a
        # stand-in socket module so it opens no connection at all. It must still
        # print its whole report, and that report must fail check_probe.
        stub = types.ModuleType("socket")
        stub.AF_INET, stub.SOCK_STREAM = 2, 1

        class StubSocket:
            def __init__(self, *args):
                pass

            def settimeout(self, seconds):
                pass

            def connect(self, address):
                raise ConnectionRefusedError("SYNTHETIC: no network in the tests")

            def close(self):
                pass

        stub.socket = StubSocket
        stub.if_nameindex = lambda: [(1, "lo"), (2, "eth0")]
        printed = io.StringIO()
        code = compile(probe_code(43210, 4321), "<probe>", "exec", dont_inherit=True)
        with mock.patch.dict(sys.modules, {"socket": stub}), contextlib.redirect_stdout(printed):
            exec(code, {"__name__": "glass_earth_probe"})
        lines = [line for line in printed.getvalue().splitlines() if line.startswith(PROBE_MARKER)]
        self.assertEqual(len(lines), 1)
        report = json.loads(lines[0][len(PROBE_MARKER):])
        self.assertEqual(
            set(report),
            {"parent_pid", "identity", "env_keys", "interfaces", "listener_reached", "hidden", "root_read_only",
             "cwd_entries", "proc_pids", "limits", "status"},
        )
        self.assertEqual(report["parent_pid"], 4321)
        self.assertIs(report["listener_reached"], False)
        self.assertEqual(report["interfaces"], [[1, "lo"], [2, "eth0"]])
        self.assertEqual(set(report["hidden"]), set(HIDDEN_FOLDERS))
        self.assertEqual(check_probe(report, SandboxLimits()), "identity")


############################ THE COMMAND ############################


class CommandTests(unittest.TestCase):
    def test_argv_has_every_layer(self):
        argv = sandbox_argv()
        self.assertEqual(argv[:6], ["sudo", "-n", "timeout", "-s", "KILL", "30"])
        self.assertEqual(
            argv[6:16],
            ["unshare", "--kill-child=SIGKILL", "--fork", "--pid", "--mount-proc", "--net", "--mount", "--ipc",
             "--uts", "--"],
        )
        self.assertEqual(argv[16:18], ["/bin/sh", "-c"])
        self.assertEqual(len(argv), 19)
        script = argv[18]
        steps = script.split("; ")
        # First the root file system turns read-only, in this mount namespace only.
        self.assertEqual(steps[0], "mount -n -o remount,bind,ro / || exit 97")
        # Each hidden folder gets an empty tmpfs owned by root; one that cannot be hidden stops the run.
        self.assertIn("for d in " + " ".join(HIDDEN_FOLDERS) + ";", script)
        self.assertIn('mount -n -t tmpfs -o size=1048576,mode=0755 none "$d" || exit 97', script)
        # The working folder: a new 32 MiB tmpfs that only nobody can use.
        self.assertIn("mount -n -t tmpfs -o size=33554432,mode=0700,uid=65534,gid=65534 none /tmp || exit 97", script)
        self.assertIn("cd /tmp || exit 97", script)
        self.assertEqual(
            steps[-2].split(),
            ["prlimit", "--as=536870912", "--cpu=20", "--nproc=16", "--fsize=16777216", "--nofile=64", "--",
             "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs", "--inh-caps=-all",
             "--bounding-set=-all", "--",
             "env", "-i", "PATH=/usr/bin:/bin", "LANG=C.UTF-8", "HOME=/tmp", "/usr/bin/python3", "-I", "-S", "-"],
        )
        # The shell stays PID 1 of the namespace and runs the code as its child: no exec, and the
        # run is not the last command, which dash would exec in place.
        self.assertEqual(steps[-1], "exit $?")
        self.assertNotIn("exec", script.split())

    def test_argv_follows_the_limits(self):
        limits = SandboxLimits(
            wall_s=7.5, cpu_s=3, address_space_bytes=2**28, processes=4, file_bytes=2**20, open_files=32,
            tmpfs_bytes=2**22,
        )
        argv = sandbox_argv(limits)
        self.assertEqual(argv[5], "7.5")
        for part in ("--as=268435456", "--cpu=3", "--nproc=4", "--fsize=1048576", "--nofile=32",
                     "size=4194304,mode=0700"):
            self.assertIn(part, argv[18])
        self.assertEqual(sandbox_argv(SandboxLimits(wall_s=10))[5], "10")
        for bad in (dict(wall_s=0), dict(wall_s=-1), dict(wall_s=3601), dict(cpu_s=0), dict(processes=True),
                    dict(output_chars=2.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SandboxLimits(**bad)


############################ ONE RUN, WITH FAKE PROCESSES ############################


class RunTests(unittest.TestCase):
    def run_with(self, code: str, process: FakeProcess, **kwargs) -> tuple[PythonRun, FakeSpawn]:
        spawn = FakeSpawn(process)
        status = kwargs.pop("status", ON)
        return run_virtual(run_python(code, status, spawn=spawn, **kwargs)), spawn

    def test_code_goes_on_stdin_not_argv(self):
        marker = "SYNTHETIC-" + os.urandom(6).hex()
        code = f"print({marker!r})\n"
        process = FakeProcess(output=f"{marker}\n".encode())
        result, spawn = self.run_with(code, process)
        ((argv, kwargs),) = spawn.calls
        self.assertEqual(list(argv), sandbox_argv())
        self.assertFalse(any(marker in part for part in argv))
        self.assertEqual(bytes(process.stdin.data), code.encode("utf-8"))
        self.assertTrue(process.stdin.closed)
        self.assertEqual(
            (kwargs["stdin"], kwargs["stdout"], kwargs["stderr"]), (subprocess.PIPE, subprocess.PIPE, subprocess.STDOUT)
        )
        self.assertEqual(result, PythonRun(text=f"{marker}\n", ok=True, kind="ok"))

    def test_spawn_gets_no_parent_environment(self):
        fakes = {
            "OPENROUTER_API_KEY": "SYNTHETIC-openrouter-key-not-real",
            "METACULUS_TOKEN": "SYNTHETIC-metaculus-token-not-real",
            "GLASS_EARTH_LEDGER_KEY": "SYNTHETIC-ledger-key-not-real-0000",
            "ASKNEWS_SECRET": "SYNTHETIC-asknews-secret-not-real",
            "GLASS_EARTH_SANDBOX_CANARY": "SYNTHETIC-canary-not-a-secret",
        }
        with mock.patch.dict(os.environ, fakes):
            result, spawn = self.run_with("print(1)", FakeProcess(output=b"1\n"))
        self.assertEqual(result.kind, "ok")
        ((argv, kwargs),) = spawn.calls
        # sudo starts with PATH and LANG only, from the root folder, in a session of its own.
        self.assertEqual(kwargs["env"], SPAWN_ENVIRONMENT)
        self.assertEqual(kwargs["cwd"], "/")
        self.assertIs(kwargs["start_new_session"], True)
        shown = json.dumps([list(argv), kwargs], default=str)
        for name, value in fakes.items():
            self.assertNotIn(name, shown)
            self.assertNotIn(value, shown)
        # Inside the sandbox, env -i leaves the code HOME, LANG and PATH only.
        self.assertIn("env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME=/tmp /usr/bin/python3 -I -S -", argv[-1])

    def test_clip_output_rules(self):
        self.assertEqual(clip_output("short", 8000), "short")
        self.assertEqual(clip_output("x" * 8000, 8000), "x" * 8000)
        clipped = clip_output("H" * 7000 + "M" * 5000 + "T" * 3000, 8000)
        self.assertEqual(clipped, "H" * 6000 + "\n[... 7000 characters cut ...]\n" + "T" * 2000)
        self.assertEqual(clip_output("anything", 0), "")

    def test_output_clipped_head_and_tail(self):
        head, middle, tail = "H" * 6000, "M" * 50000, "T" * 2000
        process = FakeProcess(output=(head + middle + tail).encode(), chunk=4096)
        result, _ = self.run_with("print('a lot')", process)
        self.assertEqual((result.kind, result.ok), ("ok", True))
        self.assertTrue(result.text.startswith(head + "\n[... "))
        self.assertTrue(result.text.endswith(tail + "\n[The output was long: only its start and its end are shown.]"))
        self.assertNotIn("M", result.text)
        # A short output is given whole.
        result, _ = self.run_with("print('a little')", FakeProcess(output=b"a little\n"))
        self.assertEqual(result.text, "a little\n")

    def test_output_scrubbed_of_secrets(self):
        given = "SYNTHETIC-given-secret-0123"
        in_environment = "SYNTHETIC-env-token-4567890"
        key_like = "sk-" + "Q" * 24
        output = f"a {given} b\nc {in_environment} d\ne {key_like} f\nplain words\n".encode()
        with mock.patch.dict(os.environ, {"GLASS_EARTH_FAKE_TOKEN": in_environment}):
            result, _ = self.run_with("print(1)", FakeProcess(output=output), secrets=[given])
        for leaked in (given, in_environment, key_like):
            self.assertNotIn(leaked, result.text)
        self.assertEqual(result.text.count(comments.REMOVED), 3)
        self.assertIn("plain words", result.text)

    def test_wall_timeout_is_a_logged_failure(self):
        process = FakeProcess(output=b"partial line\n", hang=True)
        with self.assertLogs("python_tool", level="WARNING") as logs:
            result, _ = self.run_with("import time\ntime.sleep(3600)\n", process, limits=SandboxLimits(wall_s=10))
        self.assertEqual((result.kind, result.ok), ("timeout", False))
        self.assertEqual(
            result.text, "partial line\n\n[Python was stopped at a time limit: 10 s of wall clock or 20 s of CPU.]"
        )
        self.assertEqual(process.kill_calls, 1)
        # The parent waited the wall limit and its margin on the virtual clock, then logged it,
        # with no output and no code in the log.
        self.assertEqual(
            logs.output, ["WARNING:python_tool:Python tool: a run was stopped at a time limit after 15.0 s."]
        )

    def test_exit_137_is_a_timeout(self):
        for code in (137, 124, -9):
            with self.subTest(code=code), self.assertLogs("python_tool", level="WARNING"):
                result, _ = self.run_with("while True: pass", FakeProcess(returncode=code))
                self.assertEqual((result.kind, result.ok), ("timeout", False))

    def test_exit_codes_give_ok_or_error(self):
        result, _ = self.run_with("print(2 + 2)", FakeProcess(output=b"4\n"))
        self.assertEqual(result, PythonRun(text="4\n", ok=True, kind="ok"))
        result, _ = self.run_with("pass", FakeProcess())
        self.assertEqual(result, PythonRun(text="(no output)", ok=True, kind="ok"))
        trace = "Traceback (most recent call last):\nZeroDivisionError: division by zero\n"
        result, _ = self.run_with("1 / 0", FakeProcess(output=trace.encode(), returncode=1))
        self.assertEqual(result, PythonRun(text=trace + "\n[Python exited with code 1.]", ok=False, kind="error"))
        with self.assertLogs("python_tool", level="WARNING"):
            result, _ = self.run_with("pass", FakeProcess(output=b"mount: SYNTHETIC failure\n", returncode=97))
        self.assertEqual((result.kind, result.ok), ("error", False))
        self.assertTrue(result.text.endswith("[The sandbox could not be set up, so the code did not run.]"))
        result = run_virtual(run_python(None, ON, spawn=never_spawn))  # type: ignore[arg-type]
        self.assertEqual(result, PythonRun(text="The code must be text.", ok=False, kind="error"))

    def test_off_starts_no_process(self):
        result = run_virtual(run_python("print(1)", OFF, spawn=never_spawn))
        self.assertEqual(result, PythonRun(text=f"{OFF_TEXT} Why: {OFF.why}.", ok=False, kind="off"))
        # The status a Windows runner gets reads the same way.
        windows = sandbox_status(switch=True, platform="win32")
        result = run_virtual(run_python("print(1)", windows, spawn=never_spawn))
        self.assertEqual(result.text, f"{OFF_TEXT} Why: the sandbox needs Linux, and this runner is win32.")

    def test_gate_runs_two_at_once(self):
        class GatedProcess(FakeProcess):
            def __init__(self, release: asyncio.Event, running: list) -> None:
                super().__init__()
                self.release, self.running = release, running

            async def hold(self) -> None:
                await self.release.wait()

            async def wait(self) -> int:
                await self.release.wait()
                self.running[0] -= 1
                return 0

        async def scenario():
            gate = make_gate()
            running, peak, releases = [0], [0], []

            async def spawn(*argv, **kwargs):
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                releases.append(asyncio.Event())
                return GatedProcess(releases[-1], running)

            tasks = [asyncio.ensure_future(run_python(f"print({n})", ON, spawn=spawn, gate=gate)) for n in range(3)]
            await asyncio.sleep(1)
            started_first = len(releases)
            releases[0].set()
            await asyncio.sleep(1)
            started_next = len(releases)
            for release in releases:
                release.set()
            results = await asyncio.gather(*tasks)
            return started_first, started_next, peak[0], results

        started_first, started_next, peak, results = run_virtual(scenario())
        self.assertEqual((started_first, started_next, peak), (2, 3, 2))
        self.assertEqual([result.kind for result in results], ["ok", "ok", "ok"])

    def test_a_spawn_failure_is_a_result_not_a_crash(self):
        async def broken(*argv, **kwargs):
            raise FileNotFoundError("SYNTHETIC: no sudo here")

        with self.assertLogs("python_tool", level="WARNING"):
            result = run_virtual(run_python("print(1)", ON, spawn=broken))
        self.assertEqual(result, PythonRun(text="Python could not run (FileNotFoundError).", ok=False, kind="error"))

    def test_cancel_kills_the_sandbox(self):
        async def scenario():
            process = FakeProcess(hang=True)
            task = asyncio.ensure_future(run_python("while True: pass", ON, spawn=FakeSpawn(process)))
            await asyncio.sleep(1)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            return process, task.cancelled()

        process, cancelled = run_virtual(scenario())
        self.assertTrue(cancelled)
        self.assertEqual(process.kill_calls, 1)


############################ THE NOTICE AND THE SCHEMA ############################


class NoticeTests(unittest.TestCase):
    def test_notice_and_licence_kept(self):
        source = (REPO / "python_tool.py").read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
        self.assertEqual(
            source[:2],
            [
                "# Adapted in part from nostreambot (commit 2ceefed), metaculus_bot/research/agentic/python_tool.py.",
                "# Copyright (c) 2026 No-Stream. MIT License: see third_party/nostreambot/LICENSE.",
            ],
        )
        licence = (REPO / "third_party" / "nostreambot" / "LICENSE").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(licence).hexdigest(), LICENCE_SHA256)
        self.assertTrue(licence.startswith(b"MIT License\n\nCopyright (c) 2026 No-Stream\n"))
        notice = (REPO / "third_party" / "nostreambot" / "NOTICE.md").read_text(encoding="utf-8")
        for needed in (
            "https://github.com/No-Stream/metaculus-bot",
            "2ceefed",
            "MIT License",
            "| python_tool.py | metaculus_bot/research/agentic/python_tool.py |",
        ):
            self.assertIn(needed, notice)

    def test_tool_schema_says_standard_library_only(self):
        schema = tool_schema()
        function = schema["function"]
        self.assertEqual((schema["type"], function["name"]), ("function", "run_python"))
        for words in ("standard library only", "math", "statistics", "datetime", "json", "csv", "decimal",
                      "fractions", "random", "itertools", "no network", "30 seconds", "512 MiB", "8000 characters"):
            self.assertIn(words, function["description"])
        self.assertEqual(function["parameters"]["required"], ["code"])
        # The same every time, so a cached prompt prefix stays the same.
        self.assertEqual(tool_schema(), schema)
        self.assertIn("10 seconds", tool_schema(SandboxLimits(wall_s=10))["function"]["description"])

    def test_new_files_have_no_em_dashes_or_key_shaped_strings(self):
        pattern = re.compile(r"sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}")
        for name in ("python_tool.py", "third_party/nostreambot/NOTICE.md", "tests/test_python_tool.py"):
            body = (REPO / name).read_text(encoding="utf-8")
            self.assertNotIn(chr(0x2014), body, name)
            self.assertIsNone(pattern.search(body), name)


############################ THE REAL SANDBOX (LINUX) ############################

LINUX_REASON = "needs Linux and passwordless sudo"
LINUX_LIMITS = SandboxLimits(wall_s=10)
REPORT = "glass-earth-test-report "


def passwordless_sudo_on_linux() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("sudo") is None:
        return False
    try:
        done = subprocess.run(
            ["sudo", "-n", "true"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            start_new_session=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


@unittest.skipUnless(passwordless_sudo_on_linux(), LINUX_REASON)
class LinuxSandboxTests(unittest.TestCase):
    """The real sandbox, as on GitHub's ubuntu-latest. Each run takes well under a second."""

    status: SandboxStatus

    @classmethod
    def setUpClass(cls) -> None:
        cls.status = sandbox_status(switch=True, limits=LINUX_LIMITS)

    def setUp(self) -> None:
        if self._testMethodName != "test_linux_probe_passes" and not self.status.on:
            self.skipTest(f"the sandbox is off ({self.status.why}), and test_linux_probe_passes fails for it")

    def run_code(self, code: str, **kwargs) -> PythonRun:
        return asyncio.run(run_python(code, self.status, limits=LINUX_LIMITS, **kwargs))

    def report_of(self, result: PythonRun):
        for line in result.text.splitlines():
            if line.startswith(REPORT):
                return json.loads(line[len(REPORT):])
        self.fail(f"no report in the sandbox's output ({result.kind}): {result.text[:2000]}")

    def test_linux_probe_passes(self):
        self.assertTrue(self.status.on, self.status.why)

    def test_linux_environment_is_empty(self):
        fakes = {
            "OPENROUTER_API_KEY": "SYNTHETIC-openrouter-key-" + os.urandom(8).hex(),
            "METACULUS_TOKEN": "SYNTHETIC-metaculus-token-" + os.urandom(8).hex(),
            "GLASS_EARTH_LEDGER_KEY": "SYNTHETIC-ledger-key-" + os.urandom(8).hex(),
            # Not secret-shaped, so no scrub could hide it if it got through.
            "GLASS_EARTH_SANDBOX_CANARY": "SYNTHETIC-canary-" + os.urandom(8).hex(),
        }
        code = f"import json, os\nprint({REPORT!r} + json.dumps(sorted(os.environ.items())))\n"

        async def whole_environment(*argv, **kwargs):
            # As if the parent had passed its whole environment to sudo by mistake.
            return await asyncio.create_subprocess_exec(*argv, **{**kwargs, "env": dict(os.environ)})

        with mock.patch.dict(os.environ, fakes):
            for name, spawn in (("as built", asyncio.create_subprocess_exec), ("whole environment", whole_environment)):
                with self.subTest(name):
                    result = self.run_code(code, spawn=spawn)
                    self.assertEqual(result.kind, "ok", result.text)
                    self.assertEqual(
                        dict(self.report_of(result)), {"HOME": "/tmp", "LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}
                    )
                    for value in fakes.values():
                        self.assertNotIn(value, result.text)

    def test_linux_parent_environ_unreadable(self):
        code = (
            "import json, os\n"
            f"parent = {os.getpid()}\n"
            "seen = {'me': os.getpid(), 'pid1_owner': os.stat('/proc/1').st_uid}\n"
            "try:\n"
            "    with open('/proc/%d/environ' % parent, 'rb') as f:\n"
            "        seen['parent'] = 'read %d bytes' % len(f.read())\n"
            "except OSError as error:\n"
            "    seen['parent'] = type(error).__name__\n"
            "seen['readable'] = []\n"
            "for entry in os.listdir('/proc'):\n"
            "    if entry.isdigit() and entry != str(os.getpid()):\n"
            "        try:\n"
            "            with open('/proc/' + entry + '/environ', 'rb') as f:\n"
            "                f.read()\n"
            "            seen['readable'].append(entry)\n"
            "        except OSError:\n"
            "            pass\n"
            f"print({REPORT!r} + json.dumps(seen))\n"
        )
        seen = self.report_of(self.run_code(code))
        # The parent is not in the sandbox's PID namespace at all.
        self.assertIn(seen["parent"], ("FileNotFoundError", "PermissionError"))
        # The only other process is PID 1, the root shell, whose environment nobody cannot read.
        self.assertEqual(seen["readable"], [])
        self.assertEqual(seen["pid1_owner"], 0)
        self.assertNotEqual(seen["me"], 1)

    def test_linux_no_network(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.setblocking(False)
            code = (
                "import json, socket\n"
                f"port = {listener.getsockname()[1]}\n"
                "seen = {'interfaces': [list(pair) for pair in socket.if_nameindex()]}\n"
                "for family, host in ((socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')):\n"
                "    try:\n"
                "        probe = socket.socket(family, socket.SOCK_STREAM)\n"
                "        probe.settimeout(2)\n"
                "        probe.connect((host, port))\n"
                "        seen[host] = 'connected'\n"
                "    except OSError as error:\n"
                "        seen[host] = type(error).__name__\n"
                f"print({REPORT!r} + json.dumps(seen))\n"
            )
            seen = self.report_of(self.run_code(code))
            # Nothing reached the parent's listener.
            with self.assertRaises(BlockingIOError):
                listener.accept()
        self.assertEqual(seen["interfaces"], [[1, "lo"]])
        self.assertNotEqual(seen["127.0.0.1"], "connected")
        self.assertNotEqual(seen["::1"], "connected")

    def test_linux_empty_folder_and_hidden_home(self):
        name = "a1-sandbox-test-" + os.urandom(6).hex() + ".txt"
        code = (
            "import errno, json, os\n"
            "seen = {'cwd': os.getcwd(), 'start': sorted(os.listdir('.'))}\n"
            "def listing(folder):\n"
            "    try:\n"
            "        return sorted(os.listdir(folder))\n"
            "    except FileNotFoundError:\n"
            "        return None\n"
            f"seen['hidden'] = {{folder: listing(folder) for folder in {list(HIDDEN_FOLDERS)!r}}}\n"
            f"with open({name!r}, 'w') as f:\n"
            "    f.write('left here by the test')\n"
            "try:\n"
            "    with open('big.bin', 'wb') as f:\n"
            "        f.write(b'0' * (17 * 1024 * 1024))\n"
            "    seen['big'] = 'written'\n"
            "except OSError as error:\n"
            "    seen['big'] = errno.errorcode.get(error.errno, str(error.errno))\n"
            "seen['end'] = sorted(os.listdir('.'))\n"
            f"print({REPORT!r} + json.dumps(seen))\n"
        )
        first = self.report_of(self.run_code(code))
        self.assertEqual(first["cwd"], "/tmp")
        self.assertEqual(first["start"], [])
        for folder, entries in first["hidden"].items():
            self.assertIn(entries, ([], None), folder)
        # A file over 16 MiB cannot be written.
        self.assertEqual(first["big"], "EFBIG")
        self.assertIn(name, first["end"])
        # The next run starts in a new, empty folder: the last one went with its namespace.
        second = self.report_of(self.run_code(code))
        self.assertEqual(second["start"], [])
        # And nothing reached the runner's own /tmp.
        self.assertFalse(os.path.exists(os.path.join("/tmp", name)))

    def test_linux_nothing_written_outside_the_working_folder(self):
        # Ubuntu lets anyone write in /var/crash, and PHP's /var/lib/php/sessions too where PHP is
        # installed. The read-only root stops the code there, as everywhere else outside /tmp.
        name = "a1-sandbox-test-" + os.urandom(6).hex() + ".txt"
        folders = ["/var/crash", "/var/lib/php/sessions", "/usr/local/share", "/etc", "/"]
        code = (
            "import errno, json, os\n"
            "seen = {'read_only': bool(os.statvfs('/').f_flag & os.ST_RDONLY)}\n"
            f"for folder in {folders!r}:\n"
            "    try:\n"
            f"        with open(os.path.join(folder, {name!r}), 'w') as f:\n"
            "            f.write('left here by the test')\n"
            "        seen[folder] = 'written'\n"
            "    except OSError as error:\n"
            "        seen[folder] = errno.errorcode.get(error.errno, str(error.errno))\n"
            f"print({REPORT!r} + json.dumps(seen))\n"
        )
        seen = self.report_of(self.run_code(code))
        self.assertIs(seen.pop("read_only"), True)
        self.assertEqual(sorted(seen), sorted(folders))
        for folder, outcome in seen.items():
            self.assertNotEqual(outcome, "written", folder)
            self.assertFalse(os.path.exists(os.path.join(folder, name)), folder)
        # The runner's own root is still writable for root: the remount was the sandbox's alone.
        self.assertFalse(os.statvfs("/").f_flag & os.ST_RDONLY)

    def test_linux_limits_and_identity(self):
        code = (
            "import json, os, resource, subprocess\n"
            "seen = {'ids': [os.getuid(), os.getgid(), os.geteuid(), os.getegid()], 'groups': os.getgroups()}\n"
            "names = {'as': 'RLIMIT_AS', 'cpu': 'RLIMIT_CPU', 'nproc': 'RLIMIT_NPROC', 'fsize': 'RLIMIT_FSIZE',\n"
            "         'nofile': 'RLIMIT_NOFILE'}\n"
            "seen['limits'] = {key: list(resource.getrlimit(getattr(resource, n))) for key, n in names.items()}\n"
            "with open('/proc/self/status') as lines:\n"
            "    seen['status'] = {k: v.strip() for k, _, v in (line.partition(':') for line in lines)\n"
            "                      if k in ('NoNewPrivs', 'CapEff', 'CapPrm')}\n"
            "try:\n"
            "    seen['sudo'] = subprocess.run(['sudo', '-n', 'true'], stdin=subprocess.DEVNULL,\n"
            "                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode\n"
            "except OSError as error:\n"
            "    seen['sudo'] = type(error).__name__\n"
            "try:\n"
            "    os.setuid(0)\n"
            "    seen['setuid'] = 'became root'\n"
            "except OSError as error:\n"
            "    seen['setuid'] = type(error).__name__\n"
            f"print({REPORT!r} + json.dumps(seen))\n"
        )
        seen = self.report_of(self.run_code(code))
        self.assertEqual(seen["ids"], [65534] * 4)
        self.assertEqual(seen["groups"], [])
        limits = LINUX_LIMITS
        self.assertEqual(
            seen["limits"],
            {
                "as": [limits.address_space_bytes] * 2,
                "cpu": [limits.cpu_s] * 2,
                "nproc": [limits.processes] * 2,
                "fsize": [limits.file_bytes] * 2,
                "nofile": [limits.open_files] * 2,
            },
        )
        self.assertEqual(seen["status"]["NoNewPrivs"], "1")
        self.assertEqual(int(seen["status"]["CapEff"], 16), 0)
        self.assertEqual(int(seen["status"]["CapPrm"], 16), 0)
        # sudo gives the code nothing, and nor does setuid.
        self.assertNotEqual(seen["sudo"], 0)
        self.assertEqual(seen["setuid"], "PermissionError")

    def test_linux_memory_limit_stops_a_big_allocation(self):
        code = (
            "import json\n"
            "seen = {}\n"
            "small = bytearray(64 * 1024 * 1024)\n"
            "seen['small'] = len(small)\n"
            "del small\n"
            "try:\n"
            "    big = bytearray(600 * 1024 * 1024)\n"
            "    seen['big'] = 'allocated'\n"
            "except MemoryError:\n"
            "    seen['big'] = 'MemoryError'\n"
            f"print({REPORT!r} + json.dumps(seen))\n"
        )
        self.assertEqual(self.report_of(self.run_code(code)), {"small": 64 * 2**20, "big": "MemoryError"})


if __name__ == "__main__":
    unittest.main()
