"""Flag sustained exact repetition in visible plain text, independent of SSE chunking.

Feed one detector per response, only with visible content (never with tool
arguments). Repetition can be intentional. The detector never executes or
resends a request, prints text or chooses an answer based on its score.
"""
from check_cycles import first_alarm


class VisibleLoop:
    window = 4096
    step = 512

    def __init__(self):
        self._tail = b""
        self._offset = 0
        self.at = None

    def feed(self, text):
        """Return the first alarm position in UTF-8 bytes, or None so far."""
        if self.at is not None:
            return self.at
        data = self._tail + text.encode("utf-8")
        hit = first_alarm(data, self.window, self.step, len(data))
        if hit is not None:
            self.at = self._offset + hit
            self._tail = b""
        else:
            # Start at the next unchecked window and retain less than 4 KiB.
            drop = max(0, (len(data) - self.window) // self.step + 1) * self.step
            self._tail = data[drop:]
            self._offset += drop
        return self.at
