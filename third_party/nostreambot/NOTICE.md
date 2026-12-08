# Code adapted from nostreambot

Parts of this repository are adapted from nostreambot, the Metaculus forecasting bot by No-Stream:
https://github.com/No-Stream/metaculus-bot, at commit 2ceefed (2ceefed34cba47b88340fb9eaa4586a5de74a918).

nostreambot is under the MIT License, Copyright (c) 2026 No-Stream. Its licence text is in
[LICENSE](LICENSE) in this folder, exactly as nostreambot has it at that commit. Each of our files
that adapts its code starts with a two-line notice that names the source file and this licence.

| Our file | Adapted in part from (nostreambot, commit 2ceefed) |
|---|---|
| python_tool.py | metaculus_bot/research/agentic/python_tool.py |

What python_tool.py takes from it: running model-written code in a separate python3 with -I, in new
namespaces from unshare with no network, with a reduced environment, reading the output in chunks up
to a cap, and killing the run at its time limit or when it is cancelled. The sudo sandbox around it
(a read-only root, tmpfs mounts, the user nobody, prlimit limits), the probe that checks it, and the
switch that keeps it off by default are new.
