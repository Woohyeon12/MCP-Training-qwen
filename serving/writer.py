"""Shared rendering and citation checks for both MCP transports."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from serving import insight, sector, synthesis
from serving.engine import table
from serving.memory import grounded_text
from serving.scope import Intent
from serving.summary import summarize_documents, summarize_table


@dataclass
class Writer:
    question: str
    intent: Intent
    generate: Callable
    metrics: dict
    advise: bool
    request: synthesis.Request | None
    sector_report: bool
    phase: Callable = lambda label: None
    on_evidence: Callable | None = None

    def write_response(self, prompt, budget):
        self.metrics["rag_calls"] += 1
        return self.generate(prompt, budget)

    def summarize(self, rows):
        papers = sum(bool(r.get("cn") and r.get("abstract")) for r in rows)
        articles = sum(bool(r.get("uid") and r.get("body")) for r in rows)
        before = time.monotonic()
        try:
            if rows and papers + articles == len(rows):
                return summarize_documents(
                    self.question,
                    rows,
                    self.write_response,
                    self.metrics,
                    self.phase,
                    papers=papers,
                    articles=articles,
                    advise=self.advise,
                    profile=self.intent.profile,
                )
            if digest := insight.financial_digest(rows):
                return dict(computed=True, text=digest)
            return summarize_table(self.question, rows, self.write_response)
        finally:
            self.metrics["rag_ms"] = round((time.monotonic() - before) * 1000)

    def synthesize(self, plan_steps, data, plan, notes, *, facts=None):
        before = time.monotonic()
        try:
            if self.sector_report:
                details, meta = [], {}
                if data[1]:
                    details, meta = sector.interpret(
                        self.question, plan_steps, data, self.write_response, table
                    )
                # Individual dated titles stay next to their citations. The overall
                # conclusion uses only measured coverage and literal shared phrases.
                evidence = "\n".join([facts, *[b["recap"] for b in details if b.get("recap")]])
                try:
                    if plan_steps[0].get("names") and details:
                        # The source of record binds each issuer to its industry and sample counts.
                        # The model selects the supporting passages, never reassigns numeric facts.
                        digest = facts
                    else:
                        digest = grounded_text(
                            self.question,
                            evidence,
                            "기업별 최신 제목은 예시입니다. 자료별 시점이 다를 수 있습니다."
                            if details
                            else "",
                            self.write_response,
                        )
                    details.insert(
                        0, dict(kind="text", title="기업별 보고서", value=digest, recap=facts)
                    )
                    meta["written"] = True
                except ValueError as exc:
                    meta["written"] = False
                    meta["warning"] = " / ".join(
                        filter(None, [meta.get("warning"), "보고서 문장 보류 · " + str(exc)])
                    )
                meta["calls"] = self.metrics["rag_calls"]
                return details, meta
            return synthesis.render(
                self.request,
                plan_steps,
                data,
                plan,
                notes,
                self.write_response,
                table,
                on_evidence=self.on_evidence,
                on_phase=self.phase,
            )
        finally:
            self.metrics["rag_ms"] = round((time.monotonic() - before) * 1000)
