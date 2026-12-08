"""
An event loop whose clock is virtual: asyncio.sleep(60) returns at once and
moves the loop's time() on by 60 seconds. Tests that time a batch of
questions (L2) and the dry run of a MiniBench launch use it, so they wait on
no real clock and do not depend on the time of day.

When the loop has nothing to run before its next timer, it moves its clock
to that timer instead of sleeping. Work done in another thread still wakes
it, through a real wait of at most REAL_WAIT_SECONDS.
"""

import asyncio
import selectors

REAL_WAIT_SECONDS = 0.01


class _JumpingSelector(selectors.SelectSelector):
    def __init__(self) -> None:
        super().__init__()
        self.loop: "VirtualTimeLoop | None" = None

    def select(self, timeout=None):
        ready = super().select(0)
        if ready:
            return ready
        if timeout is None:
            return super().select(REAL_WAIT_SECONDS)
        if timeout > 0 and self.loop is not None:
            self.loop.advance(timeout)
        return []


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self, start: float = 0.0) -> None:
        selector = _JumpingSelector()
        super().__init__(selector)
        selector.loop = self
        self._virtual_now = start

    def time(self) -> float:
        return self._virtual_now

    def advance(self, seconds: float) -> None:
        self._virtual_now += seconds


def run_virtual(coroutine, loop: VirtualTimeLoop | None = None):
    """Run a coroutine to the end on a virtual-time loop, and close the loop."""
    loop = loop or VirtualTimeLoop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()
