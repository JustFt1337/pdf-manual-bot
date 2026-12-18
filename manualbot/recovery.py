"""Bounded recovery of missing translations. Only the coordinator writes checkpoints."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime

import httpx

from . import archive_packets as gateway
from .archive import PROMPT, write
from .archive_review import review

MODELS = ("gpt-6.1-terra", "glm-5.3-flash")
COMPACT = (
    PROMPT
    + " Shorten each Russian translation to fit a smaller space. Keep the meaning, all numbers, warnings and control labels. Do not truncate."
)


class Halt(Exception):
    pass


def delay(response, attempt):
    header = response.headers.get("Retry-After", "")
    if header.isdecimal():
        return max(1, int(header))
    if header:
        try:
            return max(1, parsedate_to_datetime(header).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    return min(90, (15 if response.status_code == 429 else 3) * 2**attempt)


class Recovery:
    def __init__(self, client):
        self.client = client
        self.lock = threading.Lock()
        self.until = 0
        self.reason = ""
        self.transient = 0
        self.budget = 300

    def wait(self):
        while True:
            with self.lock:
                if self.reason:
                    raise Halt(self.reason)
                pause = self.until - time.monotonic()
            if pause <= 0:
                return
            time.sleep(min(2, pause))

    def pause(self, seconds):
        with self.lock:
            self.transient += 1
            self.budget -= max(
                0, time.monotonic() + seconds - max(time.monotonic(), self.until)
            )
            if seconds > 180 or self.transient >= 7 or self.budget < 0:
                self.reason = "unavailable"
            self.until = max(self.until, time.monotonic() + seconds)

    def call(self, values, attempt, compact=False):
        self.wait()
        model = MODELS[attempt % 2]
        try:
            reply, usage = gateway.ask(
                self.client,
                COMPACT if compact else PROMPT,
                json.dumps(values, ensure_ascii=False),
                model,
            )
            with self.lock:
                self.transient = 0
            return reply, [model, usage]
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (401, 402, 403):
                with self.lock:
                    self.reason = "balance" if code == 402 else "auth"
                raise Halt(self.reason) from None
            if code in (408, 429) or code >= 500:
                self.pause(delay(exc.response, attempt))
        except httpx.TransportError:
            self.pause(min(60, 3 * 2**attempt))
        except (ValueError, KeyError, IndexError, TypeError):
            pass
        return {}, None

    def fragment(self, text, attempt):
        # Retry an oversized block as independent sentences, joining only complete results.
        parts = re.split(r"(?<=[.!?;])\s+", text)
        if len(parts) == 1:
            words = text.split()
            parts = [" ".join(words[i : i + 50]) for i in range(0, len(words), 50)]
        if len(parts) < 2 or len(parts) > 20:
            return None
        out = []
        for part in parts:
            reply, _ = self.call({"0": part}, attempt)
            if not valid(part, reply.get("0")):
                return None
            out.append(reply["0"].strip())
        return " ".join(out)


# Compare digit groups in document order rather than as a bag: swapping two
# settings or reversing a decimal changes the instruction. A decimal comma and
# translated unit names do not change the groups. Treat an attached unary
# sign as a sign, not an ordinary hyphen in a name (X-12) or range (5-12).
_NUMERIC_GROUP = re.compile(r"(?:(?<![\w.])([+±−-]))?(\d+)")


def numeric_sequence(text):
    return [(("-" if sign == "−" else sign), digits)
            for sign, digits in _NUMERIC_GROUP.findall(text)]


def valid(src, value):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and numeric_sequence(src) == numeric_sequence(value)
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", value)
        and not (
            len(src.split()) > 7
            and re.search("[a-z]{3,}", src)
            and not re.search("[А-Яа-яЁё]", value)
        )
    )


def chunks(entries, limit):
    batch = []
    size = 0
    for entry in entries:
        weight = len(entry[2]) + 15
        if batch and (size + weight > limit or len(batch) >= 80):
            yield batch
            batch = []
            size = 0
        batch.append(entry)
        size += weight
    if batch:
        yield batch


def recover(client, jobs, tick):
    state = {p: json.loads(p.read_text(encoding="utf8")) for p in jobs}
    total = sum(len(d["source"]) for d in state.values())
    runner = Recovery(client)

    def pending():
        return [
            (p, k, v)
            for p, d in state.items()
            for k, v in d["source"].items()
            if not d["ru"].get(k)
        ]

    def save(p):
        d = state[p]
        d["done"] = all(d["ru"].get(k) for k in d["source"])
        if d["done"]:
            d.pop("error", None)
        write(p, d)

    # Older checkpoints predate the numeric acceptance gate. Never publish an
    # unsafe cached draft or its shortened override, even if the API is down.
    for p, d in state.items():
        dirty = False
        for key, src in d["source"].items():
            if key in d["ru"] and not valid(src, d["ru"][key]):
                del d["ru"][key]
                d.get("reviewed", {}).pop(key, None)
                dirty = True
            revised = d.get("revised", {})
            if key in revised and (key not in d["ru"] or not valid(src, revised[key])):
                del revised[key]
                dirty = True
        if dirty:
            save(p)

    def send(batch, attempt):
        try:
            reply, usage = runner.call(
                {str(i): v for i, (_, _, v) in enumerate(batch)}, attempt
            )
            if (
                len(batch) == 1
                and attempt == 4
                and len(batch[0][2]) > 350
                and not valid(batch[0][2], reply.get("0"))
            ):
                reply["0"] = runner.fragment(batch[0][2], attempt + 1)
            return reply, usage
        except Halt:
            return {}, None

    done = total - len(pending())
    tick(done, total)
    with ThreadPoolExecutor(3) as pool:
        for attempt, limit in enumerate((5100, 2600, 1000, 400, 1, 1)):
            remaining = pending()
            if not remaining or runner.reason:
                break
            futures = {
                pool.submit(send, b, attempt): b for b in chunks(remaining, limit)
            }
            for task in as_completed(futures):
                batch = futures[task]
                reply, usage = task.result()
                if usage:
                    state[batch[0][0]].setdefault("usage", []).append(usage)
                touched = set()
                for i, (p, k, src) in enumerate(batch):
                    value = reply.get(str(i))
                    if valid(src, value):
                        state[p]["ru"][k] = value.strip()
                        touched.add(p)
                        done += 1
                for p in touched:
                    save(p)
                tick(done, total)
    if runner.reason:
        return runner.reason
    try:
        runner.wait()
        review(client, jobs, accept_revision=valid)
    except (httpx.HTTPError, Halt, ValueError, KeyError, TypeError):
        pass
    return ""


def shorten(client, jobs, rows):
    runner = Recovery(client)
    changed = False
    for path, row in zip(jobs, rows, strict=True):
        if not row["miss"] or row["ocr"]:
            continue
        d = json.loads(path.read_text(encoding="utf8"))
        values = {str(k): v for k, v in row["miss"] if str(k) in d["ru"]}
        for attempt in range(2):
            if not values:
                break
            try:
                reply, _ = runner.call(values, attempt, True)
            except Halt:
                return changed
            for k, old in list(values.items()):
                v = reply.get(k)
                if (
                    valid(old, v)
                    and len(v) < len(old)
                    and re.search("[а-яА-Я]", v)
                ):
                    d.setdefault("revised", {})[k] = v.strip()
                    values.pop(k)
                    changed = True
                    write(path, d)
    return changed
