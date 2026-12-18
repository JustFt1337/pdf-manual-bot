"""Template-independent extraction, translation and composition."""

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pymupdf as pdf
from dotenv import dotenv_values

from .archive import directory, inputs, translate, write
from .archive_packets import packets, process
from .archive_review import review
from .technical_notation import compact_digit_groups, had_possible_lost_grouping


def clean(s):
    s = re.sub(r"[\x00-\x1f\s]+", " ", compact_digit_groups(s)).strip()
    return re.sub(r"(?:\.\s*){5,}", " ... ", s)


def needs_scan_ocr(page):
    text = page.get_text().strip()
    if len(text) >= 15:
        return False
    if not re.search(r"[a-zA-Z]{2}", text):
        return True
    # A short native heading can be the whole page. Only treat it as a
    # possible scan cover/header when a substantial raster is also present.
    covered = sum((pdf.Rect(im["bbox"]) & page.rect).get_area() for im in page.get_image_info())
    return covered >= 0.6 * page.rect.get_area()


def visible_scan_image(page, *, has_images=None):
    if has_images is None:
        has_images = bool(page.get_image_info())
    if not has_images:
        return False
    preview = page.get_pixmap(matrix=pdf.Matrix(0.2, 0.2), annots=False)
    return preview.color_topusage()[0] < 0.995


def read_ocr(pg, path, tessdata):
    if not path.exists():
        tp = pg.get_textpage_ocr(
            full=True,
            dpi=int(min(420, 2850 * 72 / max(pg.rect.width, pg.rect.height))),
            tessdata=str(tessdata.resolve()),
        )
        write(path, pg.get_text("words", textpage=tp))
    lines = defaultdict(list)
    for word in json.loads(path.read_text(encoding="utf8")):
        lines[tuple(word[5:7])].append(word)
    for (group, _), words in lines.items():
        parts = []
        for w in words:
            if not parts or w[0] - parts[-1][-1][2] > max(13, 1.9 * (w[3] - w[1])):
                parts.append([])
            parts[-1].append(w)
        for part in parts:
            b = pdf.Rect()
            for word in part:
                b |= pdf.Rect(word[:4])
            text = clean(" ".join(w[4] for w in part))
            if text:
                yield (
                    group,
                    {
                        "text": text,
                        "box": list(b),
                        "size": b.height * 1.17,
                        "bold": b.height > 10,
                        "color": 0x202020,
                        "horizontal": True,
                        "words": [w[:4] for w in part],
                    },
                )


def read_native(pg):
    for group, block in enumerate(
        pg.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)[
            "blocks"
        ]
    ):
        for line in block.get("lines", []):
            spans = line["spans"]
            text = clean("".join(s["text"] for s in spans))
            if not text:
                continue
            main = max(spans, key=lambda s: len(s["text"].strip()))
            yield (
                group,
                {
                    "text": text,
                    "box": list(line["bbox"]),
                    "size": main["size"],
                    "bold": bool(main["flags"] & 16),
                    "color": main["color"],
                    "horizontal": line["dir"][0] > 0.99,
                    "direction": list(line["dir"]),
                    "words": [],
                },
            )


def groups(lines):
    items = []
    previous = None
    for group, item in lines:
        r = pdf.Rect(item["box"])
        if r.is_empty:
            continue
        if previous is not None:
            pg, last = previous
            b = pdf.Rect(last["box"])
            step = r.y0 - b.y0
            join = (
                pg == group
                and item["horizontal"]
                and last["horizontal"]
                and 0.55 * b.height < step < 1.53 * b.height
                and abs(r.x0 - b.x0) < max(12, b.height * 2)
                and abs(last["size"] - item["size"]) < item["size"] * 0.26
                and last["bold"] == item["bold"]
                and not re.match(r"^([•■●]|\d+[.)]\s|[-*] )", item["text"])
                and " ... " not in item["text"] + last["text"]
                and not (
                    len(last["text"]) < 34
                    and len(item["text"]) < 42
                    and not last["text"].endswith(",")
                )
            )
            if join:
                target = items[-1]
                target["box"] = list(pdf.Rect(target["box"]) | r)
                target["text"] += " " + item["text"]
                target["words"] += item["words"]
                previous = group, item
                continue
        items.append({**item, "words": list(item["words"])})
        previous = group, item
    return items


def prepare_auto(src, root, tessdata, tick=None):
    folder = directory(src, root)
    folder.mkdir(exist_ok=True, parents=True)
    jobs = []
    with pdf.open(src) as doc:
        for i, page in enumerate(doc, 1):
            path = folder / f"{i:04}.json"
            if tick:
                tick(i - 1, len(doc))
            jobs.append(path)
            try:
                old = json.loads(path.read_text(encoding="utf8"))
            except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
                # Restore only this page from the source. Do not mask I/O
                # permission or disk failures, and don't touch valid siblings.
                old = {}
            if (not isinstance(old, dict) or not isinstance(old.get("source"), dict)
                    or not isinstance(old.get("ru"), dict)):
                old = {}
            ocr = None
            if old and isinstance(old.get("items"), list):
                version = old.get("layout_version")
                if old.get("ocr"):
                    ocr = needs_scan_ocr(page)
                    if ocr:
                        continue
                elif version == 4 or (
                    version == 3 and not any(map(had_possible_lost_grouping, old["source"].values()))
                ):
                    continue
            if ocr is None:
                ocr = needs_scan_ocr(page)
            lines = (
                read_ocr(page, path.with_suffix(".words"), tessdata)
                if ocr
                else read_native(page)
            )
            items = groups(lines)
            if not ocr:
                from .typography import table_items

                items = table_items(page, items)
            source = {
                str(j): b["text"]
                for j, b in enumerate(items)
                if re.search("[a-zA-Z]{2}", b["text"])
                and not re.fullmatch(r"(?:https?://|www\.)\S+", b["text"])
            }
            lookup = {
                old["source"][k]: v
                for k, v in old.get("ru", {}).items()
                if k in old.get("source", {})
            }
            cached = {k: lookup[v] for k, v in source.items() if v in lookup}
            carry = {}
            if old and old.get("source") == source:
                cached = old.get("ru", {})
                carry = {field: old[field] for field in ("revised", "reviewed", "usage") if field in old}
            write(
                path,
                {
                    **carry,
                    "scan": False,
                    "ocr": ocr,
                    "source": source,
                    "items": items,
                    "ru": cached,
                    "layout_version": 4,
                    "done": cached.keys() == source.keys(),
                },
            )
    return jobs


def request(client, jobs, workers, tick=None):
    from concurrent.futures import as_completed

    def counts(p):
        d = json.loads(p.read_text(encoding="utf8"))
        return len(d["ru"]), len(d["source"])

    stats = {p: counts(p) for p in jobs}

    def update(paths):
        if tick:
            for p in paths:
                stats[p] = counts(p)
            tick(sum(v[0] for v in stats.values()), sum(v[1] for v in stats.values()))

    update([])
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(2):
            pending = list(packets(jobs, 5100))
            if not pending:
                break
            tasks = {pool.submit(process, client, g): g for g in pending}
            for task in as_completed(tasks):
                task.result()
                update(tasks[task])
        for group in packets(jobs):
            list(pool.map(lambda path: translate(client, path), group))
            update(group)
    review(client, jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("local/auto-cache"))
    parser.add_argument("--output", type=Path, default=Path("output/auto"))
    parser.add_argument("--tessdata", type=Path, default=Path("local/ocr"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    sources = inputs(args.source, args.cache)
    if not sources or args.workers < 1:
        parser.error("Invalid input")
    if not args.prepare_only:
        from .auto_layout import batch_outputs
        try:
            batch_outputs(sources, args.output)
        except ValueError as exc:
            parser.error(str(exc))
    jobs = []
    for src in sources:
        jobs.extend(prepare_auto(src, args.cache, args.tessdata))
    if args.translate:
        key = dotenv_values(".env")["FUNPAY_API_KEY"]
        with httpx.Client(
            headers={"Authorization": "Bearer " + key}, timeout=85
        ) as client:
            request(client, list(dict.fromkeys(jobs)), args.workers)
            from .auto_scan import segments

            segments(client, sources, args.cache, args.workers)
    if not args.prepare_only:
        from .auto_layout import compose_auto

        compose_auto(sources, args.cache, args.output, args.workers)


if __name__ == "__main__":
    main()
