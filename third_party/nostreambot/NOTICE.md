# Code adapted from nostreambot

Parts of this repository are adapted from nostreambot, the Metaculus forecasting bot by No-Stream:
https://github.com/No-Stream/metaculus-bot, at commit 2ceefed (2ceefed34cba47b88340fb9eaa4586a5de74a918).

nostreambot is under the MIT License, Copyright (c) 2026 No-Stream. Its licence text is in
[LICENSE](LICENSE) in this folder, exactly as nostreambot has it at that commit. Each of our files
that adapts its code starts with a two-line notice that names the source file and this licence.

| Our file | Adapted in part from (nostreambot, commit 2ceefed) |
|---|---|
| python_tool.py | metaculus_bot/research/agentic/python_tool.py |
| agent_loop.py | metaculus_bot/research/agentic/loop.py, loop_state.py, llm.py, driver_prompt.py and tool_schemas.py |
| web_tools.py | metaculus_bot/research/wayback.py, resolution_url_scan.py and agentic/tools.py |

What python_tool.py takes from it: running model-written code in a separate python3 with -I, in new
namespaces from unshare with no network, with a reduced environment, reading the output in chunks up
to a cap, and killing the run at its time limit or when it is cancelled. The sudo sandbox around it
(a read-only root, tmpfs mounts, the user nobody, prlimit limits), the probe that checks it, and the
switch that keeps it off by default are new.

What agent_loop.py takes from it: the shape of each model request (cache marks on the system message and the
last message, the provider pinned with no fallbacks, parallel tool calls, the reasoning effort passed through,
no temperature), the replay of each assistant message with its reasoning details or thinking blocks exactly as
they came, the tool schema shape, three prompt rules (the batching rule and the compute-from-primary-data rule
word for word, the no-forecast-during-research rule cut to what applies), one nudge for a turn with no tool
call, and "Tool call cancelled." for a call left unanswered. The limits (calls, time and money, each leaving
room for the forecast), the question cap on the meter, the final turn through the live forecast functions and
everything about shadow mode are new.

What web_tools.py takes from it: the unwrapping of nested Wayback captures to the address they copy
(wayback.innermost_url, widened here to every Wayback host and capture shape), the platform check made on
that innermost address with the host matched exactly or as a parent domain
(resolution_url_scan.is_metaculus_self_ref), and the 8,000-character fetch window (agentic/tools.py). The
other refusal layers (decoding, base64, refused hosts, every redirect hop, pinned addresses, whole-page and
sentence checks), the marked data blocks, the metered search and the news search are new.
