"""Ephemeral, process-local result handles; never accept client supplied counts."""

import time
from collections import OrderedDict
from copy import deepcopy
from secrets import token_urlsafe
from threading import Lock

from settings import EXECUTION


class ResultCache:
    def __init__(
        self,
        ttl=EXECUTION["cache_ttl_seconds"],
        size=EXECUTION["cache_entries"],
        max_bytes=EXECUTION["cache_bytes"],
    ):
        self.ttl, self.size = ttl, size
        self.max_bytes = max_bytes
        self.used = 0
        self.entries = OrderedDict()
        self.lock = Lock()

    def _expire(self, now):
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self._evict()

    def _evict(self):
        _, entry = self.entries.popitem(last=False)
        self.used -= entry[3]

    def put(self, scope, step):
        if step["output"].get("error") or step["output"].get("result_complete") is not True:
            return None
        token = token_urlsafe(24)
        item = {key: deepcopy(step[key]) for key in ("tool", "arguments", "output")}
        import json

        length = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        if length > self.max_bytes:
            return None
        with self.lock:
            self._expire(time.monotonic())
            self.entries[token] = (time.monotonic() + self.ttl, scope, item, length)
            self.used += length
            while len(self.entries) > self.size or self.used > self.max_bytes:
                self._evict()
        return token

    def get(self, scope, token):
        if not token:
            return None
        with self.lock:
            self._expire(time.monotonic())
            entry = self.entries.get(token)
            if not entry or entry[1] != scope:
                return None
            self.entries.move_to_end(token)
            self.entries[token] = (time.monotonic() + self.ttl, *entry[1:])
            return deepcopy(entry[2])


REPORTS = ResultCache()
