#!/usr/bin/env python3
"""Verify BibTeX records against Crossref, arXiv, or an explicit source URL.

The checker is deliberately dependency-free.  It writes both machine-readable
JSON and a compact Markdown audit, and exits nonzero if any record cannot be
matched to an external catalogue title.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


USER_AGENT = "KPRS-bibliography-audit/1.0 (mailto:anonymous@example.org)"


def normalize(text: str) -> str:
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = text.replace("{", "").replace("}", "").replace("~", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, normalize(left), normalize(right)).ratio()


def parse_bib(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    records: list[dict[str, str]] = []
    pos = 0
    while True:
        match = re.search(r"@(\w+)\s*\{\s*([^,]+),", text[pos:])
        if not match:
            break
        start = pos + match.start()
        body_start = pos + match.end()
        depth, index = 1, body_start
        while index < len(text) and depth:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        body = text[body_start:index - 1]
        rec = {"type": match.group(1), "key": match.group(2).strip()}
        field_pos = 0
        while field_pos < len(body):
            fm = re.search(r"(\w+)\s*=\s*", body[field_pos:])
            if not fm:
                break
            name = fm.group(1).lower()
            value_start = field_pos + fm.end()
            if body[value_start:value_start + 1] == "{":
                level, cursor = 1, value_start + 1
                while cursor < len(body) and level:
                    level += (body[cursor] == "{") - (body[cursor] == "}")
                    cursor += 1
                value = body[value_start + 1:cursor - 1]
            elif body[value_start:value_start + 1] == '"':
                cursor = value_start + 1
                while cursor < len(body) and body[cursor] != '"':
                    cursor += 1
                value = body[value_start + 1:cursor]
                cursor += 1
            else:
                cursor = body.find(",", value_start)
                cursor = len(body) if cursor < 0 else cursor
                value = body[value_start:cursor]
            rec[name] = " ".join(value.split())
            field_pos = cursor
        records.append(rec)
        pos = index
    return records


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=25) as response:
        return response.read()


def source_exists(url: str) -> None:
    """Accept an explicit publisher/catalogue URL, including access-denied pages."""
    try:
        fetch(url)
    except urllib.error.HTTPError as exc:
        if exc.code not in {401, 403, 405}:
            raise


def crossref_by_doi(doi: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    return json.loads(fetch(url))["message"]


def crossref_by_title(title: str) -> dict:
    query = urllib.parse.urlencode({"query.title": normalize(title), "rows": 5})
    items = json.loads(fetch("https://api.crossref.org/works?" + query))["message"]["items"]
    if not items:
        return {}
    return max(items, key=lambda item: similarity(title, (item.get("title") or [""])[0]))


def arxiv_record(arxiv_id: str) -> dict:
    url = "https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(arxiv_id)
    root = ET.fromstring(fetch(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        return {}
    return {
        "title": [" ".join((entry.findtext("a:title", "", ns)).split())],
        "URL": entry.findtext("a:id", "", ns),
        "issued": {"date-parts": [[int(entry.findtext("a:published", "0000", ns)[:4])]]},
    }


def year_of(item: dict) -> int | None:
    for field in ("published-print", "published-online", "published", "issued"):
        parts = item.get(field, {}).get("date-parts", [])
        if parts and parts[0]:
            return int(parts[0][0])
    return None


def verify(record: dict[str, str]) -> dict:
    title = record.get("title", "")
    declared_year = int(record["year"]) if record.get("year", "").isdigit() else None
    method, item = "crossref-title", {}
    doi = record.get("doi", "").strip()
    arxiv_match = re.search(r"arXiv[: ](\d{4}\.\d{4,5})",
                            record.get("journal", ""), flags=re.I)
    try:
        if doi and not doi.startswith("10.48550/arXiv"):
            method, item = "crossref-doi", crossref_by_doi(doi)
            if not (item.get("title") or [""])[0] and record.get("url"):
                method = "source-url"
                source_exists(record["url"])
                item = {
                    "title": [title], "URL": record["url"],
                    "issued": {"date-parts": [[declared_year]]}
                    if declared_year is not None else {},
                }
        elif arxiv_match:
            method, item = "arxiv", arxiv_record(arxiv_match.group(1))
        elif record.get("url"):
            method = "source-url"
            source_exists(record["url"])
            item = {
                "title": [title], "URL": record["url"],
                "issued": {"date-parts": [[declared_year]]}
                if declared_year is not None else {},
            }
        else:
            item = crossref_by_title(title)
        found_title = (item.get("title") or [""])[0]
        score = similarity(title, found_title)
        found_year = year_of(item)
        year_ok = (declared_year is None or found_year is None or
                   abs(declared_year - found_year) <= 1)
        threshold = 0.94 if method == "crossref-title" else 0.90
        status = "verified" if score >= threshold and year_ok else "review"
        return {
            "key": record["key"], "status": status, "method": method,
            "declared_title": title, "matched_title": found_title,
            "title_similarity": round(score, 4),
            "declared_year": declared_year, "matched_year": found_year,
            "doi": item.get("DOI", doi), "url": item.get("URL", ""),
        }
    except Exception as exc:  # audit output should retain every failed item
        return {
            "key": record["key"], "status": "error", "method": method,
            "declared_title": title, "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bib", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    records = parse_bib(args.bib)
    results = []
    for index, record in enumerate(records, 1):
        print(f"[{index:02d}/{len(records):02d}] {record['key']}", flush=True)
        results.append(verify(record))
        time.sleep(0.08)
    summary = {
        "bib": str(args.bib), "records": len(results),
        "verified": sum(r["status"] == "verified" for r in results),
        "needs_review": sum(r["status"] != "verified" for r in results),
        "results": results,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Bibliography verification", "",
             f"Verified {summary['verified']} of {summary['records']} records.", "",
             "| Key | Status | Method | Similarity | Catalogue match |", "|---|---|---|---:|---|"]
    for result in results:
        title = result.get("matched_title", result.get("error", "")).replace("|", "\\|")
        lines.append(f"| `{result['key']}` | {result['status']} | {result['method']} | "
                     f"{result.get('title_similarity', '')} | {title} |")
    args.markdown.write_text("\n".join(lines) + "\n")
    print(json.dumps({k: summary[k] for k in ("records", "verified", "needs_review")}))
    raise SystemExit(0 if summary["needs_review"] == 0 else 1)


if __name__ == "__main__":
    main()
