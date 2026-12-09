"""Check a public code tree against the original private corpus. Reports counts, paths and lines only."""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import datasets


WIDTH = 32
SOURCE_IDS = {
    "stock_code", "business_number", "business_registeration_number", "business_registration_number",
    "br_num", "corp_num", "corporation_number", "applicant_code", "applicate_number",
    "application_number", "register_number", "cn", "url_md5", "doi", "url", "news_id",
    "paper_id", "patent_id",
}
NAMES = {"company_name", "applicant_name"}
DOCUMENT_FIELDS = {
    "title", "invention_title", "abstract", "content", "problem", "solution", "effects",
    "technical_field", "main_products", "body", "article_body",
}
ANSWER_FIELDS = {"goal", "reason", "text", "summary", "rationale", "explanation", "value"}
IDENTIFIER = re.compile(r"(?<![a-z0-9])(?:[a-z0-9][a-z0-9-]{4,79})(?![a-z0-9])")
ENTITY = re.compile(r"(?<![\w가-힣])(?:[a-z가-힣][\w가-힣&·().-]{1,68})(?![\w가-힣])")


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


def windows(text, width=WIDTH):
    return (text[i:i+width] for i in range(len(text)-width+1))


def source_strings(path):
    if path.suffix not in (".json", ".md", ".py") and path.name != ".gitattributes":
        raise ValueError(f"Unexpected public file format {path.suffix!r}")
    text = path.read_text(encoding="utf8")
    yield from enumerate(text.splitlines(), 1)
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and type(node.value) in (int, str):
                yield node.lineno, str(node.value)


def portfolio(public):
    texts = []
    grams = set()
    raw_ids, names, exact_values = defaultdict(set), defaultdict(set), defaultdict(set)
    for path in sorted(public.rglob("*")):
        rel = path.relative_to(public)
        if not path.is_file() or ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        for line, val in source_strings(path):
            val = normalize(val)
            if len(val) < 2:
                continue
            pos = (rel.as_posix(), line)
            texts.append((pos, val))
            exact_values[val].add(pos)
            for v in IDENTIFIER.findall(val):
                raw_ids[v].add(pos)
            for v in ENTITY.findall(val):
                names[v].add(pos)
            grams.update(windows(val))
    return texts, grams, raw_ids, names, exact_values


def private_values(obj, document=False):
    if isinstance(obj, list):
        for item in obj:
            yield from private_values(item, document)
    elif isinstance(obj, dict):
        for field, val in obj.items():
            if isinstance(val, (list, dict)):
                yield from private_values(val, document)
                continue
            if type(val) not in (str, int):
                continue
            if field in SOURCE_IDS:
                yield "identifier", val
            if field in NAMES:
                yield "entity", val
            if field == "question" or (field == "content" and obj.get("role") == "user"):
                yield "question", val
            elif document and field in DOCUMENT_FIELDS:
                yield "document", val
            if field == "content" and obj.get("role") == "assistant":
                try:
                    answer = json.loads(val)
                except (ValueError, TypeError):
                    yield "answer", val
                else:
                    yield from answer_values(answer)


def answer_values(obj):
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, str) and key in ANSWER_FIELDS:
                yield "answer", val
            elif isinstance(val, (dict, list)):
                yield from answer_values(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from answer_values(val)


def original_files(data):
    files = datasets.read_manifest(data)
    patterns = (
        "work/mcp-four-source-1000-20261102/source/",
        "/cases5000_e1/delivery/", "/release_v2_10k/export_10k/inputs/",
        "/release_v2_10k/export_10k/traces/", "work/mcp-evidence-linked-qlora-1000-20261113/source/",
        "work/mcp-trajectory-qlora-20261110/source/", "work/mcp-trajectory-qlora-20261110/evaluation/cases.private",
        "project/results/practical-v3-20261209/data/test_private", "/expansion/source/train.jsonl",
    )
    for row in files:
        name = row.get("restore", "")
        if any(p in name for p in patterns) and name.endswith((".json", ".jsonl")):
            yield row, "/mcp-four-source-1000-20261102/source/" in name


def values_from_file(data, row, documents):
    with datasets.stored(data, row) as stream:
        if datasets.consume(stream) != (row["stored_sha256"], row["stored_bytes"]):
            raise ValueError(f"Input checksum mismatch {row['path']}")
    with datasets.original(data, row) as f:
        if row["restore"].endswith(".jsonl"):
            for line in f:
                if line.strip():
                    yield from private_values(json.loads(line), documents)
        else:
            yield from private_values(json.load(f), documents)


def audit(public, data):
    texts, grams, ids, names, exact = portfolio(public)
    positions, fingerprints = defaultdict(set), defaultdict(set)
    source_counts = Counter()
    known = defaultdict(set)
    controls = {}
    file_count = 0
    for row, is_document in original_files(data):
        file_count += 1
        for kind, s in values_from_file(data, row, is_document):
            val = normalize(s)
            if not val:
                continue
            source_counts[kind] += 1
            if val in known[kind]:
                continue
            known[kind].add(val)
            if kind in ("identifier", "entity"):
                # Token detection also catches an identifier next to punctuation or inside a code line.
                lookup = ids if kind == "identifier" else names
                for variant in {val, val.replace("-", "")}:
                    for pos in lookup.get(variant, set()) | exact.get(variant, set()):
                        positions[pos].add(kind)
            elif len(val) >= WIDTH:
                fingerprints[kind].update(g for g in windows(val) if g in grams)
            elif len(val) >= 12 and val in exact:
                for pos in exact[val]:
                    positions[pos].add(kind)
            if len(val) >= (8 if kind in ("entity", "identifier") else WIDTH) and kind not in controls:
                controls[kind] = val
    if file_count < 15 or any(kind not in source_counts for kind in ("identifier", "entity", "document", "question", "answer")):
        raise ValueError("Incomplete private corpus")
    for pos, text in texts:
        for gram in windows(text):
            for kind, hits in fingerprints.items():
                if gram in hits:
                    positions[pos].add(kind)
    return {"code_files": len({p for (p, _), _ in texts}), "source_files": file_count,
            "width": WIDTH, "values_read": dict(source_counts),
            "distinct_values": {k:len(v) for k,v in known.items()},
            "controls_present": sorted(controls),
            "matches": [{"file": p, "line": l, "kinds": sorted(k)} for (p,l),k in sorted(positions.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--json", type=Path, help="Optional report destination outside the public checkout")
    args = parser.parse_args()
    if args.json and args.json.resolve().is_relative_to(args.code.resolve()):
        parser.error("Keep the generated audit report outside the source checkout")
    result = audit(args.code.resolve(), args.data.resolve())
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps({**result, "matches":len(result["matches"])}, ensure_ascii=False))
    return bool(result["matches"])


if __name__ == "__main__":
    raise SystemExit(main())
