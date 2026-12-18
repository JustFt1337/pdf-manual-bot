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
from .archive_review import is_interface_heading, review
from .auto_budget import RequestLimitReached
from .language import EN_PROHIBITION, RU_NEGATION, switch_positions
from .tag_wording import named_tags_preserved, split_descriptive_absence
from .technical_values import preserves_technical_values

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
        except RequestLimitReached:
            with self.lock:
                if not self.reason:
                    self.reason = "request-limit"
            raise Halt(self.reason) from None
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
            return None, None
        out = []
        for part in parts:
            reply, _ = self.call({"0": part}, attempt)
            issue = translation_issue(part, reply.get("0"))
            if issue:
                return None, issue
            out.append(reply["0"].strip())
        return " ".join(out), None


# Catch obviously untranslated short instructions, but leave isolated/uppercase
# panel markings and proper names to the existing label/layout handling.
_SHORT_INSTRUCTION = re.compile(
    r"^\s*(?:please\s+)?(?:connect|disconnect|press|hold|unplug|insert|remove|"
    r"select|turn|set|use|switch|keep|check|read|clean|open|close|avoid)\s+"
    r"(?:[A-Za-z][\w-]*|[0-9])", re.I
)
_EXTRA_NEGATION = re.compile(r"\b(?:(?:mustn|shouldn|mayn)['’]t|may\s+not)\b", re.I)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_EXPLICIT_SWITCH = re.compile(
    r"""(?:"(?:ON|OFF)"|[“«‘'](?:ON|OFF)[”»’']|\b(?:ON\s*/\s*OFF|OFF\s*/\s*ON)\b"""
    r"|(?i:\b(?:position|marked|label(?:led|ed)?|set\b[^.!?\n]{0,40}\bto))\s+(?:ON|OFF)\b)"
)


def translation_issue(src, target):
    """Classify a rejected candidate without persisting the rejected text."""
    if (
        not isinstance(src, str)
        or not isinstance(target, str)
        or not target.strip()
        or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", target)
    ):
        return "invalid-translation"
    if not preserves_technical_values(src, target):
        return "technical-values"
    if is_interface_heading(src):
        return None if src.strip() == target.strip() else "critical-wording"
    prohibition = EN_PROHIBITION.search(src) or _EXTRA_NEGATION.search(src)
    if not _CYRILLIC.search(target) and (
        prohibition
        or (len(src.split()) > 7 and re.search("[a-z]{3,}", src))
        or (not src.isupper() and _SHORT_INSTRUCTION.search(src))
    ):
        return "invalid-translation"
    if prohibition:
        remaining = split_descriptive_absence(src, target)
        if remaining is None:
            return "critical-wording"
        en, ru = remaining
        if (EN_PROHIBITION.search(en) or _EXTRA_NEGATION.search(en)) and not RU_NEGATION.search(ru):
            return "critical-wording"
    if not named_tags_preserved(src, target):
        return "critical-wording"
    labels = [state for m in _EXPLICIT_SWITCH.finditer(src) for state in switch_positions(m[0])]
    if labels and labels != switch_positions(target):
        return "critical-wording"
    return None


def valid(src, value):
    return translation_issue(src, value) is None


# A transient omission must not erase a mismatch actually seen on an earlier
# attempt. Keep the highest-priority known failure only while the source must
# fill in for missing translated text. Approved drafts clear it, even when a
# later optional editing/shortening suggestion was rejected.
_ISSUE_PRIORITY = {"invalid-translation": 0, "critical-wording": 1, "technical-values": 2}


def _stronger_issue(first, second):
    if _ISSUE_PRIORITY.get(second, -1) > _ISSUE_PRIORITY.get(first, -1):
        return second
    return first


def _remember_issue(data, key, issue):
    checks = data.get("translation_checks", {})
    previous = checks.get(key)
    chosen = _stronger_issue(previous, issue) if issue else None
    if chosen == previous:
        return False
    if chosen:
        data.setdefault("translation_checks", {})[key] = chosen
    else:
        del checks[key]
        if not checks:
            del data["translation_checks"]
    return True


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


def recover(client, jobs, tick, *, on_review=None):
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
        raw_checks = d.get("translation_checks")
        checks = (
            {key: issue for key, issue in raw_checks.items()
             if key in d["source"] and isinstance(issue, str) and issue in _ISSUE_PRIORITY}
            if isinstance(raw_checks, dict) else {}
        )
        dirty = "translation_checks" in d and (not checks or raw_checks != checks)
        if checks:
            d["translation_checks"] = checks
        else:
            d.pop("translation_checks", None)
        for key, src in d["source"].items():
            if key in d["ru"]:
                issue = translation_issue(src, d["ru"][key])
                if issue:
                    del d["ru"][key]
                    d.get("reviewed", {}).pop(key, None)
                    dirty = True
                dirty = _remember_issue(d, key, issue) or dirty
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
                try:
                    fragment, fragment_issue = runner.fragment(batch[0][2], attempt + 1)
                except Halt:
                    # Preserve diagnostic evidence from the original full draft.
                    return reply, usage, None
                if fragment is None:
                    return reply, usage, fragment_issue
                if combined_issue := translation_issue(batch[0][2], fragment):
                    return reply, usage, combined_issue
                reply["0"] = fragment
            return reply, usage, None
        except Halt:
            return {}, None, None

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
                reply, usage, fragment_issue = task.result()
                if usage:
                    state[batch[0][0]].setdefault("usage", []).append(usage)
                touched = set()
                for i, (p, k, src) in enumerate(batch):
                    value = reply.get(str(i))
                    issue = translation_issue(src, value)
                    # fragment_issue is only returned for a single-item batch.
                    issue = _stronger_issue(issue, fragment_issue)
                    if _remember_issue(state[p], k, issue):
                        touched.add(p)
                    if issue is None:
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
        if on_review is not None:
            on_review(done, total)
        review(client, jobs, accept_revision=valid, same_values=preserves_technical_values)
    except RequestLimitReached:
        return "request-limit"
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
                    and valid(d.get("source", {}).get(k, old), v)
                    and len(v) < len(old)
                    and re.search("[а-яА-Я]", v)
                ):
                    d.setdefault("revised", {})[k] = v.strip()
                    values.pop(k)
                    changed = True
                    write(path, d)
    return changed
