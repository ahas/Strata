"""The prompt store of Qwen4 on strata-q4-lite: slot files (SAVE / RESTORE) kept for the conversations the engine leaves and for the system turns many conversations share, so a prompt
that returns to one of them resumes from its file instead of being read again.

Service._prompt_store_step decides when to save and restore; this module keeps the folder: which files there are and the ids each holds, which one matches a prompt, and what goes when the
budget or the disk is short.  It is used only inside the request's single turn (the Service FIFO), so it takes no lock.

    STRATA_Q4_PROMPT_STORE_MIB=<budget>       on when above 0; the folder is <slot_save_path>/store
    STRATA_Q4_PROMPT_STORE_FREE_MIB=<floor>   a save is skipped when it would leave less free on the disk (default 4096)
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from array import array
from dataclasses import dataclass

ENV_BUDGET = "STRATA_Q4_PROMPT_STORE_MIB"
ENV_FLOOR = "STRATA_Q4_PROMPT_STORE_FREE_MIB"
ENV_CKPT = "STRATA_Q4_PROMPT_CKPT"               # the engine's own variable: its prompt-end checkpoint pool
ENV_CKPT_SLOTS = "STRATA_Q4_PROMPT_CKPT_SLOTS"   # and its size, 1 to 8
CKPT_SLOTS = 4                                   # (the engine's default)
CKPT_MIN = 64                                    # the engine keeps no checkpoint of a prompt shorter than this
FOLDER = "store"
SUFFIX = ".q4slot"
PREFIX, PARK = "prefix", "park"                  # a system turn many conversations share / the conversation the engine left
MIN_TOKENS = 1024                                # a shorter prompt is read faster than a file is restored
MIN_GAIN = 512                                   # a restore must skip at least this many tokens
HEAD = 64                                        # a file that shares fewer ids with a prompt than this is not tried against it
FREE_FLOOR = 4 << 30                             # a save is skipped when it would leave less than this free on the disk
MIB = 1 << 20


def common_start(a, b) -> int:
    """How many leading ids two sequences of one type share (slice compares: prompts reach hundreds of thousands of tokens)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class StoreIds(list):
    """A prompt as Service.prepare returns it for a Qwen4 request on a store: the ids, and `resplice(held, note)`, the same request's prompt as it is once the engine holds `held`
    (its ids, or None for what the engine holds now), from the ids before the first splice."""

    def __init__(self, ids, resplice):
        super().__init__(ids)
        self.resplice = resplice


@dataclass
class Entry:
    name: str
    kind: str
    ids: array
    size: int
    used: float


def whole_mib(name: str, env=None, default: int = 0) -> int:
    """The whole number of MiB in the variable `name`; `default` when it is unset or not one."""
    raw = (os.environ if env is None else env).get(name, "").strip()
    return int(raw) if raw.isdigit() else default


def checkpoint_pool(env=None) -> bool:
    """Whether the engine started with its prompt-end checkpoint pool (the engine reads the variable the same way: anything but empty, 0, false, off or no)."""
    return (os.environ if env is None else env).get(ENV_CKPT, "").strip().lower() not in ("", "0", "false", "off", "no")


def checkpoint_slots(env=None) -> int:
    """The size of the engine's checkpoint pool: 0 when it is off, else STRATA_Q4_PROMPT_CKPT_SLOTS when that is 1 to 8 (the engine reads it with atoi), else 4."""
    if not checkpoint_pool(env):
        return 0
    found = re.match(r"\s*[+-]?\d+", (os.environ if env is None else env).get(ENV_CKPT_SLOTS, ""))
    return int(found.group()) if found and 1 <= int(found.group()) <= 8 else CKPT_SLOTS


def pool_reach(pool, ids) -> int:
    """How many tokens of the prompt `ids` the engine resumes from its checkpoint pool when it holds no conversation `ids` continues: the longest checkpoint that is a strict prefix of
    it (q4_serve.hpp: a checkpoint is the whole prompt it was made at, `pos` its length; one is used only when the new prompt is longer and starts with all of it).  `pool`: the prompts
    of the checkpoints, oldest first.  0 when none is."""
    return max((len(c) for c in pool if len(c) < len(ids) and list(ids[:len(c)]) == c), default=0)


def pool_start(pool, ids, held) -> list:
    """The pool once the engine has chosen where to start the prompt `ids` and before it makes its own checkpoint.  `held`: the ids of the conversation it holds (None for none known).
    A prompt that continues it leaves the pool as it is; else the longest checkpoint the prompt continues is restored and the longer ones go; else the engine starts from nothing and the
    pool is emptied.  The checkpoints at or past the prompt's length go in every case (the engine makes one at its end, and the same position is never kept twice)."""
    if held and len(ids) >= len(held) and common_start(ids, held) >= len(held) - 1:
        kept = list(pool)
    else:
        reach = pool_reach(pool, ids)
        kept = [c for c in pool if len(c) <= reach] if reach else []
    return [c for c in kept if len(c) < len(ids)]


def pool_end(pool, ids, slots: int) -> list:
    """The pool once the engine has read the prompt `ids`: its checkpoint at the end of it (a prompt of CKPT_MIN ids or more), the oldest going when the `slots` are full."""
    return [*pool, list(ids)][-slots:] if slots and len(ids) >= CKPT_MIN else list(pool)


def budget_mib(env=None) -> int:
    """The budget in MiB from STRATA_Q4_PROMPT_STORE_MIB; 0 (off) when it is unset, not a whole number or not above 0."""
    return whole_mib(ENV_BUDGET, env)


class PromptStore:
    def __init__(self, root: str, budget: int, *, min_tokens: int = MIN_TOKENS, min_gain: int = MIN_GAIN, head: int = HEAD, free_floor: int = FREE_FLOOR, free_bytes=None, clock=time.time):
        self.folder = os.path.join(root, FOLDER)
        self.budget, self.min_tokens, self.min_gain, self.head, self.free_floor = budget, min_tokens, min_gain, head, free_floor
        self.free_bytes = free_bytes or (lambda: shutil.disk_usage(self.folder).free)
        self.clock = clock
        self.entries: dict[str, Entry] = {}
        self.loaded = False

    @classmethod
    def from_environment(cls, root: str | None, env=None) -> "PromptStore | None":
        mib = budget_mib(env)
        return cls(root, mib * MIB, free_floor=whole_mib(ENV_FLOOR, env, FREE_FLOOR // MIB) * MIB) if mib and root else None

    def load(self, read_ids, most: int) -> list[str]:
        """The index, from the headers of the files in the folder (`read_ids(path, most)`: StrataEngine.slot_file_ids); done once, when the engine is up and its context known.  A file
        that cannot be read (not a slot file, cut, longer than the context) is deleted.  -> the names deleted."""
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        gone = []
        for name in sorted(os.listdir(self.folder)):
            if not name.endswith(SUFFIX):
                continue
            path = os.path.join(self.folder, name)
            ids = read_ids(path, most)
            try:
                info = os.stat(path)
            except OSError:
                continue
            if ids is None or not name.startswith((PREFIX + "-", PARK + "-")):
                self.remove_file(path)
                gone.append(name)
                continue
            self.entries[name] = Entry(name, name.split("-", 1)[0], array("i", ids), info.st_size, info.st_mtime)
        self.loaded = True
        self.evict()
        return gone

    def path(self, entry_or_name) -> str:
        return os.path.join(self.folder, entry_or_name.name if isinstance(entry_or_name, Entry) else entry_or_name)

    @staticmethod
    def name_for(kind: str, ids) -> str:
        """A file's name: its kind, its length and a hash of its ids (the same ids are the same file)."""
        return f"{kind}-{len(ids)}-{hashlib.sha1(array('i', ids).tobytes()).hexdigest()[:16]}{SUFFIX}"

    def covers(self, ids) -> bool:
        """Does a file already hold `ids` (or more, starting with them)?"""
        want = array("i", ids)
        return any(len(e.ids) >= len(want) and e.ids[:len(want)] == want for e in self.entries.values())

    def holds_exactly(self, ids) -> bool:
        want = array("i", ids)
        return any(e.ids == want for e in self.entries.values())

    def room_for(self, tokens: int) -> str | None:
        """None when a file of `tokens` ids may be written; else why not (the budget, or the disk's floor).  A file's size is not known before the engine writes it: the stored files' bytes
        per id stand for it."""
        have = sum(len(e.ids) for e in self.entries.values())
        per = sum(e.size for e in self.entries.values()) / have if have else 0.0
        need = int(per * tokens)
        if need > self.budget:
            return f"about {need // MIB} MiB is more than the whole budget ({self.budget // MIB} MiB)"
        try:
            free = self.free_bytes()
        except OSError as e:
            return f"the disk cannot be read ({e})"
        if free - need < self.free_floor:
            return f"{free // MIB} MiB free would be left below {self.free_floor // MIB} MiB"
        return None

    def add(self, name: str, kind: str, ids) -> Entry | None:
        """The engine has written `name` (its ids `ids`, from the file's header): index it, drop the park files it continues, evict to the budget.  None when the file is not there."""
        try:
            size = os.stat(self.path(name)).st_size
        except OSError:
            return None
        entry = self.entries[name] = Entry(name, kind, array("i", ids), size, self.clock())
        if kind == PARK:
            for e in [e for e in self.entries.values() if e.kind == PARK and e is not entry and len(e.ids) < len(entry.ids) and entry.ids[:len(e.ids)] == e.ids]:
                self.drop(e)
        self.evict(keep=entry)
        return entry if name in self.entries else None

    def used(self, entry: Entry) -> None:
        """A restore is a use: the least recently used file goes first, also after a restart (the file's modification time)."""
        entry.used = self.clock()
        try:
            os.utime(self.path(entry), (entry.used, entry.used))
        except OSError:
            pass

    def drop(self, entry: Entry) -> None:
        self.entries.pop(entry.name, None)
        self.remove_file(self.path(entry))

    def evict(self, keep: Entry | None = None) -> list[str]:
        """Least recently used files go until the files fit the budget; `keep` goes last (a file larger than the budget goes too).  -> the names."""
        gone = []
        while sum(e.size for e in self.entries.values()) > self.budget and self.entries:
            order = sorted(self.entries.values(), key=lambda e: (e is keep, e.used))
            gone.append(order[0].name)
            self.drop(order[0])
        return gone

    def match(self, prompt, splice):
        """-> (entry, the prompt as `splice(entry's ids)` makes it) for the longest file whose ids are a strict prefix of the prompt once the client's dropped reasoning is put back
        (`splice(held ids)` -> the prompt for an engine holding them: Service's qwen4_dialect.splice_resident_why), or None.  Files that share fewer than `head` ids with the prompt are
        not tried."""
        want = array("i", prompt)
        for e in sorted(self.entries.values(), key=lambda e: len(e.ids), reverse=True):
            if common_start(e.ids, want) < min(self.head, len(e.ids)):
                continue
            out = splice(e.ids.tolist())
            if len(out) > len(e.ids) and array("i", out[:len(e.ids)]) == e.ids:
                return e, out
        return None

    @staticmethod
    def remove_file(path: str) -> None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
