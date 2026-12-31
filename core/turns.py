"""One turn at a time.

A turn is anything that calls the model and then changes the conversation: a
message, a heartbeat, a due reminder. Two at once would each save a history the
other never saw, and lose messages.
"""

import asyncio


class TurnLock:
    """Async lock the task holding it may enter again.

    A channel holds the turn while it delivers voice notes and pictures, and
    the engine enters it again inside handle_message. Waiting turns run in the
    order they arrived.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._owner = None
        self._depth = 0

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    async def __aenter__(self):
        task = asyncio.current_task()
        if self._owner is not task:
            await self._lock.acquire()
            self._owner = task
        self._depth += 1
        return self

    async def __aexit__(self, *exc):
        self._depth -= 1
        if not self._depth:
            self._owner = None
            self._lock.release()
