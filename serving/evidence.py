"""Request-local reads shared by the controller and the final renderer."""

from contextlib import AbstractContextManager
from copy import deepcopy

from serving.indicators import verified_values
from settings import fingerprint
from tools.config import TOOLS
from tools.query import Query
from tools.store import Store


class Evidence(AbstractContextManager):
    """Do not open SQLite for conversation or clarification. Never share rows across clients."""

    def __init__(self, factory=Store):
        self.factory = factory
        self.store = None
        self.responses = {}

    @property
    def reads(self):
        return len(self.responses)

    def __call__(self, name, args):
        key = fingerprint([name, args])
        if key not in self.responses:
            if self.reads >= TOOLS["max_reads"]:
                raise ValueError("한 요청의 로컬 조회 한도를 초과했습니다.")
            if self.store is None:
                self.store = self.factory()
            self.responses[key] = self.store(name, args)
        return deepcopy(self.responses[key])

    def __exit__(self, *args):
        if self.store is not None:
            self.store.db.close()
        self.responses.clear()


class Lookup:
    """Bind each source action to its observed inputs and preserve the original search filters."""

    def __init__(self, reader, previous=None, select_values=None):
        self.select_values = select_values
        self.previous = previous
        self.q = Query(reader)
        self.searches = {}

    def __call__(self, n, step, parents):
        self.q.step = n
        if step["op"] == "previous":
            if not self.previous:
                raise ValueError("직전 결과가 없습니다.")
            if self.previous.get("selection"):
                self.searches[n] = self.previous["selection"]
            if "summary" in self.previous:
                return [{"summary": self.previous["summary"]}]
            return self.previous["rows"]
        if step["op"] == "rollup":
            source = self.searches[step["from"]]
            self.searches[n] = source
            return self.q.rollup(step, source)
        if parents and not parents[0]:
            raise ValueError("선행 조회 결과가 비어 있습니다.")
        rows = self.q.fetch(step, parents[0] if "from" in step else [])
        if step["op"] == "news_values":
            rows, note = verified_values(step, rows, self.select_values)
            if note:
                self.q.warnings.append(note)
        options = self.q.selections.get(n, [])
        if len(options) == 1:
            kind, args = options[0]
            self.searches[n] = {"name": kind, "args": {k: v for k, v in args.items() if k != "limit"}}
        return rows
