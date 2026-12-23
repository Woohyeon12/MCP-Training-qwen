"""Observe each result before expanding document searches. No live SQL or external lookup."""

import re
import time
from dataclasses import dataclass

from core.executor import dispatch
from core.schema import validate
from serving.brief import LABEL
from serving.citations import (
    body,
    compact,
    grounded_terms,
    paper_scope,
    proposals,
    relationship,
    summarize,
)
from serving.engine import progress_blocks, structure, table
from serving.scope import Intent, search_field
from serving.verify import record_issues, verify_answer
from tools.query import Query, normal


@dataclass(frozen=True)
class Subject:
    raw: str
    name: str
    code: str = ""


def resolve(mentions, registry, corroborate):
    """Bind exact identifiers first. Require independent evidence for a short name."""
    firms = [r for r in registry if r.get("company") and r.get("code")]
    active = [r for r in firms if r.get("sector") and r.get("business")]

    def candidates(raw):
        key = normal(raw)
        exact = [r for r in firms if normal(r["company"]) == key or r["code"] == raw]
        if exact:
            return exact
        contained = [r for r in active if key in normal(r["company"])]
        if contained or len(key) < 2:
            return contained

        # Ordered characters can be embedded after a legal prefix or a brand initial.
        def contains_in_order(name):
            letters = iter(normal(name))
            return all(ch in letters for ch in key)

        return [r for r in active if contains_in_order(r["company"])]

    pools = {raw: candidates(raw) for raw, _ in mentions}
    subjects = []
    for raw, choices in pools.items():
        key = normal(raw)
        if choices and (
            len(choices) > 1 or key not in normal(choices[0]["company"]) and choices[0]["code"] != raw
        ):
            opts = [r["company"] for r in choices]
            # Use an independently resolved peer when available. For two abbreviated names
            # a single OR query covers the peer pool, never the model's unverified expansion.
            peers = [
                pool
                for v, pool in pools.items()
                if v != raw and 1 <= len(pool) <= 9 and not any(r["company"] in opts for r in pool)
            ]
            peer = min(peers, key=len, default=[])
            others = [r["company"] for r in peer]
            pick = corroborate(raw, opts, others)
            choices = [r for r in choices if r["company"] == pick]
            if len(choices) != 1:
                raise ValueError(
                    f"{raw}의 정식 기업명을 확인하지 못했습니다. 후보 " + ", ".join(opts[:5])
                )
        if len(choices) > 1:
            raise ValueError(f"{raw} 기업명 중복")
        if choices:
            item = choices[0]
            target = Subject(raw, item["company"], item["code"])
        else:
            # News can cover unlisted entities. Never assign an issuer on that basis.
            if len(key) < 3:
                raise ValueError(f"{raw}의 약칭을 확인하지 못했습니다.")
            target = Subject(raw, raw)
        if target.name not in {s.name for s in subjects}:
            subjects.append(target)
    return subjects


def conjunctive_terms(question, phrase):
    """Relax word order only when the user did not ask for a literal phrase."""
    if not phrase or re.search(
        r"""['"“”‘’]|그대로|문구|연속|정확히|띄어쓰기|제목에|키워드에|포함된""", question
    ):
        return []
    words = phrase.split()
    if not 2 <= len(words) <= 4 or len(set(words)) != len(words):
        return []
    if any(not re.fullmatch(r"[가-힣a-zA-Z0-9]{2,}", word) for word in words):
        return []
    return words


def span_text(span):
    if not span:
        return ""
    a, b = span
    return str(a) + "년" if a == b else f"{a}~{b}년"


def tally(rows):
    """Compare complete counts, not the number of displayed documents."""
    if not rows:
        return []
    out = [table("기간별 전체 일치 건수", rows)]
    if (
        len(rows) == 2
        and rows[0]["subject"] == rows[1]["subject"]
        and rows[0]["자료"] == rows[1]["자료"]
    ):
        a, b = rows
        diff = b["count"] - a["count"]
        label = (
            f"두 번째 기간에 {abs(diff):,}건 " + ("더 많습니다." if diff > 0 else "더 적습니다.")
            if diff
            else "두 기간의 수가 같습니다."
        )
        value = f"{a['period']} {a['count']:,}건, {b['period']} {b['count']:,}건입니다. " + label
        if all("날짜·제목 중복 제외" in r for r in rows):
            x, y = (r["날짜·제목 중복 제외"] for r in rows)
            value += f" 같은 날 같은 제목을 한 건으로 묶으면 {x:,}건과 {y:,}건입니다."
            if (y - x) * diff < 0:
                value += " 중복 처리 기준에 따라 증감 방향이 바뀝니다."
        out.insert(
            0, dict(kind="text", title=a["subject"] + " · " + a["자료"] + " 건수 비교", value=value)
        )
    return out


class Research:
    def __init__(self, question, brief, reader, generate, metrics, notify=None, update=None):
        self.question = question
        self.brief = brief
        self.intent = Intent(question)
        self.query = Query(reader)
        self.generate = generate
        self.metrics = metrics
        self.notify = notify
        self.update = update
        self.steps = []
        self.plan = {"nodes": [], "max_depth": 0}
        self.frames = {}
        self.data = {}
        self.tables = []
        self.facts = []
        self.groups = []
        self.totals = []
        self.issues = []
        self.expected = []
        self.unique_titles = {}

    def write(self, prompt, budget):
        self.metrics["rag_calls"] += 1
        start = time.monotonic()
        try:
            return self.generate(prompt, budget)
        finally:
            self.metrics["rag_ms"] = self.metrics.get("rag_ms", 0) + round(
                (time.monotonic() - start) * 1000
            )

    def begin(self, op, args, goal, parents=(), kind="mcp"):
        step = {"op": op, **args}
        if op == "companies" and not args:
            step["scope"] = "registry"
        if parents:
            step["from" if op == "summary" else "requires"] = list(dict.fromkeys(parents))
        self.steps.append(step)
        node = structure(self.steps)["nodes"][-1]
        node.update(goal=goal, kind=kind, status="진행 중")
        self.plan["nodes"].append(node)
        self.plan["max_depth"] = max(self.plan["max_depth"], node["depth"])
        self.query.step = node["id"]
        if self.notify:
            self.notify(self.plan)
        return node

    def finish(self, node, label, calls, blocks=(), ok=True):
        node.update(output=label, calls=calls, status="완료" if ok else "일부 확인")
        if self.update:
            self.update(dict(kind="step", node=node.copy(), blocks=progress_blocks(blocks)))

    def fetch(self, op, args, goal, parents=(), *, supporting=False):
        node = self.begin(op, args, goal, parents)
        step = node["id"]
        start = len(self.query.trace)
        try:
            # The receipt is a replayable plan step. Never send provenance keys as data filters.
            node_step = validate({"steps": self.steps})[-1]
            rows = dispatch(node_step, self.data, lambda step, _: self.query.fetch(step, []))
        except ValueError as exc:
            self.finish(node, str(exc), len(self.query.trace) - start, ok=False)
            raise
        calls = len(self.query.trace) - start
        if not calls:
            self.metrics["cache_hits"] += 1
        trace = next((t for t in self.query.trace if t["tool"] == op and t["args"] == args), {})
        count = trace.get("matched")
        if "unique_titles" in trace:
            self.unique_titles[step] = trace["unique_titles"]
        label = (f"전체 {count:,}건 중 " if count is not None else "") + f"{len(rows)}건 확인"
        if supporting:
            self.data[step] = rows
            self.finish(node, label, calls)
            return rows, step, count
        self.data[step] = rows
        blocks = []
        if rows:
            b = table(goal + " · " + label, rows)
            b.update(step=step, fold=True)
            blocks.append(b)
            self.tables.append(b)
            self.frames[step] = dict(
                rows=rows,
                result_complete=True,
                sources=[trace.get("source", "")],
                selection=dict(name=op, args={k: v for k, v in args.items() if k != "limit"}),
            )
        self.finish(node, label, calls, blocks)
        return rows, step, count

    def subjects(self):
        if not self.brief.entities:
            return [Subject("", "")]
        rows, _, _ = self.fetch("companies", {}, "기업 명부 조회", supporting=True)
        self.subject_parents = [1]
        subjects = resolve(self.brief.entities, rows, self.corroborate)
        self.profiles = [
            {k: r.get(k) for k in ("company", "sector", "business")}
            for r in rows
            if r.get("code") in {s.code for s in subjects if s.code}
        ]
        if self.profiles and re.search("사업|업종|제품", self.question):
            self.facts.append(table("기업 명부에서 확인한 업종과 사업", self.profiles))
        labels = [
            (s.raw + " → " if s.raw != s.name else "")
            + s.name
            + (" · " + s.code if s.code else " · 명칭 검색")
            for s in subjects
        ]
        self.facts.append(dict(kind="text", title="조회 대상", value="\n".join(labels)))
        return subjects

    def corroborate(self, raw, options, others):
        # Reject a short-name guess without a clear lead in distinct co-mentions.
        if not others or len(options) > 40:
            return None
        args = dict(term=others[0], field="title", limit=100)
        if len(others) > 1:
            args.update(also=others[1:], logic="or")
        rows, step, _ = self.fetch(
            "news", args, "약칭의 문맥 대조 · 함께 언급된 기업", [1], supporting=True
        )
        self.subject_parents.append(step)
        titles = {normal(row.get("title")) for row in rows}
        ranking = sorted(
            ((sum(normal(name) in title for title in titles), name) for name in options), reverse=True
        )
        votes, leader = ranking[0]
        if votes < 3 or len(ranking) > 1 and votes < 3 * ranking[1][0]:
            return None
        scope = f"‘{others[0]}’" if len(others) == 1 else f"상대 기업 후보 {len(others)}곳"
        self.facts.append(
            dict(
                kind="text",
                title="약칭 해석 · 추정",
                value=f"{scope} 관련 최근 기사 제목 {len(titles)}개 중 {votes}개에서 ‘{leader}’ 표기를 확인해 ‘{raw}’의 후보로 사용했습니다.",
            )
        )
        return leader

    def arguments(self, source, subject, terms):
        q = self.question
        args = {}
        words = list(terms)
        if source == "patents" and subject.name:
            if not subject.code:
                raise ValueError(subject.name + " 출원인 코드 미확인")
            args["codes"] = [subject.code]
        elif subject.name:
            # A corporate query keeps the registered entity separate from literal topic words.
            if source == "papers" and subject.code and terms:
                args["affiliation"] = subject.name
            else:
                words.insert(0, subject.name)
        if words:
            args["term"] = words[0]
            if len(words) > 1:
                args["also"] = words[1:]
        if source == "news":
            args["field"] = search_field(q, source) or (
                "all" if self.brief.relation or len(words) > 1 else "title"
            )
        elif source == "papers":
            requested = search_field(q, source)
            # A company's own papers need an author affiliation. Explicit topical searches
            # retain their field and can include mentions in the abstract.
            if not subject.name:
                args["field"] = requested if requested and requested != "all" else "text"
            else:
                args["field"] = (
                    ("text" if requested in (None, "affiliation", "all") else requested)
                    if "affiliation" in args
                    else requested or ("affiliation" if subject.code else "all")
                )
        else:
            args["field"] = search_field(q, source) or "all"
        return args

    def collect(self, source, subject, span, terms, parents, link=""):
        # Split before paging so a recent period cannot crowd out earlier documents.
        label = " · ".join(
            x for x in (subject.name or " + ".join(terms), span_text(span), LABEL[source]) if x
        )
        args = self.arguments(source, subject, terms)
        count = self.intent.size(source)
        if self.intent.suggestions and not re.search(
            r"(?:뉴스|기사|논문|특허).{0,9}(?:건|편)", self.question
        ):
            count = None
        size = count or (60 if self.brief.relation else 10)
        if (
            source == "news"
            and span
            and not count
            and not self.brief.relation
            and not self.brief.linked
            and not re.search("최신|최근", self.question)
        ):
            args["sampling"] = "spread"
        if source == "news" and self.brief.relation:
            args["sampling"] = "passage"
        if size > 100:
            raise ValueError("원문 표시 수가 100건을 초과합니다.")
        spans = [span]
        if self.intent.windows and span and span[1] > span[0]:
            spans = [(y, y) for y in range(span[0], span[1] + 1)]
        group = dict(
            label=label,
            source=source,
            terms=list(dict.fromkeys(v for v in (args.get("term"), *terms) if v)),
            rows=[],
            ids=[],
            span=span,
            link=link,
            field=args.get("field"),
            affiliation=args.get("affiliation"),
        )
        totals = []
        for sub in spans:
            params = dict(args, limit=size)
            if sub:
                params["years"] = list(sub)
            title = label + (" · " + span_text(sub) if len(spans) > 1 else "")
            items, index, total = self.fetch(source, params, title, parents)
            # Keep the empty exact search in the trace. Relax only word order within
            # the same source, dates and fields. Never split company or identifier filters.
            if (
                not items
                and not subject.name
                and source in ("papers", "patents")
                and not link
                and not self.brief.linked
                and not self.intent.windows
                and len(terms) == 1
                and len(self.steps) + len(self.brief.sources) < 11
                and params.get("field") in ("text", "all", "topic")
            ):
                words = conjunctive_terms(self.question, params.get("term"))
                if words:
                    follow = dict(params, term=words[0], also=words[1:])
                    items, index, total = self.fetch(
                        source, follow, title + " · 단어 모두 포함", parents
                    )
                    if items:
                        group["terms"] = words
                        self.facts.append(
                            dict(
                                kind="text",
                                title=label + " · 검색 기준",
                                value="연속 문구 일치가 없어 같은 문서에 "
                                + " · ".join(words)
                                + " 단어가 모두 있는 결과를 사용했습니다.",
                            )
                        )
            if items:
                self.tables[-1]["subject"] = subject.name or " + ".join(terms)
                self.tables[-1]["documentSource"] = source
                self.tables[-1]["searchTerm"] = subject.raw or args.get("term")
            group["ids"].append(index)
            if type(total) is int:
                totals.append(total)
            group["rows"].extend(items)
        if group["rows"] and count and len(group["rows"]) < count:
            self.issues.append(f"{label} · 요청한 {count}건 중 {len(group['rows'])}건만 확인")
        if (
            len(totals) == len(spans)
            and not link
            and (span or self.brief.relation or self.intent.windows)
        ):
            total = dict(
                subject=subject.name or " + ".join(terms),
                period=span_text(span) or "전체",
                자료=LABEL[source],
                count=sum(totals),
            )
            if all(i in self.unique_titles for i in group["ids"]):
                total["날짜·제목 중복 제외"] = sum(self.unique_titles[i] for i in group["ids"])
            self.totals.append(total)
        return group

    def next_group(self, seed, subject, span, target):
        if not seed["rows"]:
            raise ValueError("선행 문서가 없어 연계 검색을 보류했습니다.")
        node = self.begin("summary", {}, "조회한 본문에서 후속 검색어 추출", seed["ids"], "llm")
        exclude = (subject.raw, subject.name)
        words = grounded_terms(self.question, seed["rows"], self.write, exclude)
        self.finish(node, ", ".join(words) or "원문 검색어 미확인", 1, ok=bool(words))
        for term in words[:6]:
            branch = self.collect(target, subject, span, [term], [node["id"]], term)
            hits = [
                r
                for r in branch["rows"]
                if term.casefold() in (compact(r.get("title")) + " " + body(r)).casefold()
            ]
            if not hits:
                continue
            branch["rows"] = hits
            seed["rows"] = [
                r
                for r in seed["rows"]
                if term.casefold() in (compact(r.get("title")) + " " + body(r)).casefold()
            ]
            seed["link"] = term
            seed["terms"].append(term)
            self.facts.append(
                dict(
                    kind="text",
                    title="원문에서 확인한 연결어",
                    value=f"‘{term}’이 양쪽 자료에 등장합니다. 같은 기술어가 확인된 후보이며 직접적인 제품 적용 여부는 미확인입니다.",
                )
            )
            return branch
        raise ValueError("선행 자료의 검색어를 후속 문서에서 확인하지 못했습니다.")

    def run(self):
        self.subject_parents = []
        subjects = self.subjects()
        windows = self.brief.windows
        common_period = []
        if len(subjects) > 1 and not windows[0] and self.brief.sources == ("news",):
            # Use a common observation year even when the two latest headlines differ in date.
            seen = []
            for subject in subjects:
                args = self.arguments("news", subject, self.brief.terms)
                rows, index, _ = self.fetch(
                    "news_counts",
                    dict(args, by="year"),
                    subject.name + " · 기사 수록 기간",
                    self.subject_parents,
                )
                common_period.append(index)
                seen.append({int(x["period"]) for x in rows if x["count"]})
            shared = set.intersection(*seen)
            if not shared:
                raise ValueError("기업들이 공통으로 등장하는 뉴스 비교 연도가 없습니다.")
            year = max(shared)
            windows = ((year, year),)
            self.facts.append(
                dict(
                    kind="text",
                    title="비교 기준",
                    value=f"모든 대상에 기사가 있는 최근 공통 연도인 {year}년 표본을 비교했습니다.",
                )
            )
        for subject in subjects:
            for span in windows:
                seed = None
                for source in self.brief.sources:
                    expected = " · ".join(
                        x
                        for x in (
                            subject.name or " + ".join(self.brief.terms),
                            span_text(span),
                            LABEL[source],
                        )
                        if x
                    )
                    self.expected.append(expected)
                    try:
                        if self.brief.linked and source != self.brief.sources[0]:
                            if not seed:
                                raise ValueError("선행 문서 미확인")
                            group = self.next_group(seed, subject, span, source)
                            group["label"] = expected
                        else:
                            group = self.collect(
                                source,
                                subject,
                                span,
                                self.brief.terms,
                                common_period or self.subject_parents,
                            )
                        if not group["rows"]:
                            raise ValueError("일치 자료 없음")
                        self.groups.append(group)
                        seed = group
                    except ValueError as exc:
                        self.issues.append(expected + " · " + str(exc)[:115])
        self.issues.extend(self.query.warnings)
        self.issues.extend(record_issues(self.steps, self.data))
        self.facts = tally(self.totals) + self.facts
        if self.totals:
            self.metrics["calculation_count"] += 1
        citations = []
        references = [i for g in self.groups for i in g["ids"]]
        if references:
            target = "relation" if self.brief.relation and len(self.groups) == 1 else "synthesis"
            node = self.begin(
                "summary", {"target": "synthesis"}, "자료별 근거 대조 및 종합", references, "llm"
            )
            start = self.metrics["rag_calls"]
            try:
                if target == "relation":
                    text, citations, problems = relationship(self.question, self.groups[0], self.write)
                else:
                    text, citations, problems = summarize(
                        self.question,
                        self.groups,
                        self.write,
                        incomplete=len(self.groups) < len(self.expected),
                    )
                self.issues.extend(problems)
                self.facts.extend(text)
                if self.intent.suggestions and citations and not problems:
                    self.facts.extend(
                        proposals(
                            self.question,
                            self.intent.suggestions,
                            getattr(self, "profiles", []),
                            citations,
                            self.write,
                        )
                    )
            except (ValueError, TypeError, RuntimeError) as exc:
                self.issues.append("근거 검증 보류 · " + str(exc)[:130])
            if not citations:
                for group in self.groups:
                    excerpts = [compact(body(r))[:150] for r in group["rows"][:3] if body(r)]
                    if excerpts:
                        self.facts.append(
                            dict(
                                kind="text",
                                title=group["label"] + " · 원문 발췌 (종합 보류)",
                                value="\n".join(v + "…" for v in excerpts),
                            )
                        )
            cited = {item["group"] for item in citations}
            absent = [k for k in self.expected if k not in cited]
            if absent and target != "relation":
                self.issues.append("인용 근거 누락 · " + ", ".join(absent))
            if absent and not self.issues:
                self.issues.append("요청한 관계를 뒷받침하는 인용 근거가 없습니다.")
            node["analysis"] = {"cited": [i["id"] for i in citations]}
            self.finish(
                node,
                f"요청 자료 {len(self.expected)}개 중 {len(cited)}개 인용",
                self.metrics["rag_calls"] - start,
                ok=not absent,
            )
        if self.brief.entities:
            self.facts.extend(paper_scope(self.groups))
        self.metrics["mcp_calls"] = len(self.query.trace)
        notes = list(dict.fromkeys(self.query.notes))
        notes.append(
            "전체 일치 수는 수록 ID 기준입니다. 내용 비교에는 조회한 본문·초록 표본만 사용했습니다."
        )
        if len(self.brief.sources) > 1:
            notes.append(
                "자료별 수록 기간이 다를 수 있어 같은 시점의 사건이나 인과관계로 단정할 수 없습니다."
            )
        blocks = (
            self.facts
            + self.tables
            + [dict(kind="text", title="자료 범위와 계산 기준", value="\n".join(notes), fold=True)]
        )
        result = dict(
            route="plan",
            plan=self.steps,
            responseMode="observed",
            state="partial" if self.issues else "complete",
            heading="확인 가능한 결과" if self.issues else "조회·분석 결과",
            executionPlan=self.plan,
            blocks=blocks,
            note=" / ".join(dict.fromkeys(self.issues)),
            trace=self.query.trace,
        )
        rows = self.frames[max(self.frames)]["rows"] if self.frames else []
        output = dict(
            rows=rows,
            result_complete=not self.issues,
            sources=notes,
            cited_dates=[c["date"] for c in citations],
        )
        verify_answer(self.question, self.steps, result, output)
        result["validation"].update(
            issues=list(dict.fromkeys(self.issues + result["validation"]["issues"])),
            required_groups=self.expected,
            cited_groups=list(dict.fromkeys(c["group"] for c in citations)),
            citations=[dict(id=c["id"], group=c["group"], date=c["date"]) for c in citations],
        )
        return result, output, self.frames, self.steps
