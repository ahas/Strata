"""The prompt store of Qwen4 on strata-q4-lite (serve/qwen4_prompt_store.py): the index kept in a folder (no engine), and the server's hook (Service._prompt_store_step) end to end on
tools/q4s_mock_engine.py with its slot files.

    python -m pytest serve/test_qwen4_prompt_store.py
"""
from __future__ import annotations

import contextlib
import io
import os
import struct
import sys
import tempfile
import time
import unittest
from array import array
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import qwen4_dialect, qwen4_prompt_store as qps  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from serve.test_qwen4_serve_e2e import Harness, post_json  # noqa: E402

IM_START, IM_END, THINK_END, ASSISTANT, USER = 1, 2, 3, [4], [5]
MIB = qps.MIB


def slot_file(ids, sig=b"q4slot model=m/1") -> bytes:
    return b"Q4SLOT01" + struct.pack("<II", 1, len(sig)) + sig + struct.pack("<i", len(ids)) + struct.pack(f"<{len(ids)}i", *ids) + b"state"


def write_slot(folder: Path, name: str, ids, pad: int = 0) -> Path:
    path = folder / name
    path.write_bytes(slot_file(ids) + b"\0" * pad)
    return path


class Clock:
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        self.now += 1
        return self.now


class Index(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.free = 100 << 30
        self.clock = Clock()

    def store(self, budget=10 * MIB, **kw):
        s = qps.PromptStore(str(self.root), budget, min_tokens=8, min_gain=4, head=8, free_floor=kw.pop("free_floor", 1 << 30), free_bytes=lambda: self.free, clock=self.clock, **kw)
        os.makedirs(s.folder, exist_ok=True)
        return s

    def add(self, store, kind, ids, pad=0):
        name = store.name_for(kind, ids)
        write_slot(Path(store.folder), name, ids, pad)
        return store.add(name, kind, ids)

    def test_the_index_is_rebuilt_from_the_files_and_what_cannot_be_read_goes(self):
        s = self.store()
        self.add(s, qps.PARK, range(100, 130))
        self.add(s, qps.PREFIX, range(200, 215))
        folder = Path(s.folder)
        (folder / "park-9-abc.q4slot").write_bytes(b"not a slot file")
        (folder / "park-9-def.q4slot").write_bytes(slot_file(range(10))[:30])
        (folder / "stray-1-abc.q4slot").write_bytes(slot_file(range(10)))
        (folder / "notes.txt").write_text("not ours")
        again = self.store()
        gone = again.load(StrataEngine.slot_file_ids, 4096)
        self.assertEqual(sorted(gone), ["park-9-abc.q4slot", "park-9-def.q4slot", "stray-1-abc.q4slot"])
        self.assertEqual(sorted((e.kind, len(e.ids)) for e in again.entries.values()), [(qps.PARK, 30), (qps.PREFIX, 15)])
        self.assertEqual(sorted(os.listdir(folder)), sorted(["notes.txt", *again.entries]))
        self.assertTrue(again.loaded)

    def test_a_file_longer_than_the_context_is_not_kept(self):
        s = self.store()
        self.add(s, qps.PARK, range(100, 130))
        self.assertEqual(self.store().load(StrataEngine.slot_file_ids, 20), [s.name_for(qps.PARK, range(100, 130))])

    def test_the_longest_file_the_prompt_continues_matches(self):
        s = self.store()
        short = self.add(s, qps.PREFIX, range(100, 120))
        long = self.add(s, qps.PARK, range(100, 140))
        self.add(s, qps.PARK, [100, 101, 102, 103, 104, 105, 106, 107, 108, 999, 110, 111, 112, 113])         # another conversation
        splice = lambda held: list(range(100, 160)) if list(range(100, 160))[:len(held)] == list(held) else list(range(100, 160))   # noqa: E731
        entry, out = s.match(list(range(100, 160)), splice)
        self.assertIs(entry, long)
        self.assertEqual(out, list(range(100, 160)))
        self.assertIsNot(entry, short)
        self.assertIs(s.match(list(range(100, 140)), lambda held: list(range(100, 140)))[0], short)      # a file is a strict prefix: the prompt must go on past it
        self.assertIsNone(s.match([7] * 50, lambda held: [7] * 50))

    def reasoning_case(self):
        """A conversation the engine held with its reasoning, and the next prompt as a client that drops reasoning sends it."""
        system = [IM_START, 6, *range(20, 40), IM_END, 9]
        first = [IM_START, *USER, *range(50, 60), IM_END, 9]
        held = [*system, *first, IM_START, *ASSISTANT, 100, 101, THINK_END, 200, 201]                           # all fed, the turn's end not yet
        prompt = [*system, *first, IM_START, *ASSISTANT, THINK_END, 200, 201, IM_END, 9, IM_START, *USER, 70, 71, IM_END, 9, IM_START, *ASSISTANT]
        return held, prompt

    def splice(self, prompt):
        return lambda held: qwen4_dialect.splice_resident(prompt, held, im_start=IM_START, im_end=IM_END, think_end=THINK_END, assistant=ASSISTANT, decode=lambda ids: "".join(map(chr, ids)))

    def test_a_client_that_drops_the_reasoning_still_matches(self):
        held, prompt = self.reasoning_case()
        s = self.store()
        entry = self.add(s, qps.PARK, held)
        self.assertEqual(qps.common_start(array("i", held), array("i", prompt)), held.index(100))                 # the two part where the reasoning starts
        found = s.match(prompt, self.splice(prompt))
        self.assertIsNotNone(found)
        self.assertIs(found[0], entry)
        self.assertEqual(found[1][:len(held)], held)                                                              # the engine's own reasoning went back in
        self.assertEqual(found[1][len(held):], [IM_END, 9, IM_START, *USER, 70, 71, IM_END, 9, IM_START, *ASSISTANT])

    def test_a_reply_the_client_changed_does_not_match(self):
        held, prompt = self.reasoning_case()
        s = self.store()
        self.add(s, qps.PARK, held)
        prompt[prompt.index(200)] = 300
        self.assertIsNone(s.match(prompt, self.splice(prompt)))

    def test_the_least_recently_used_file_goes_first_and_a_restore_is_a_use(self):
        s = self.store(budget=3 * MIB + 1000)
        a = self.add(s, qps.PARK, range(100, 120), pad=MIB)
        b = self.add(s, qps.PARK, range(200, 220), pad=MIB)
        c = self.add(s, qps.PARK, range(300, 320), pad=MIB)
        self.assertEqual(sorted(s.entries), sorted([a.name, b.name, c.name]))
        s.used(a)
        d = self.add(s, qps.PREFIX, range(400, 420), pad=MIB)
        self.assertEqual(sorted(s.entries), sorted([a.name, c.name, d.name]))              # b was the least recently used
        self.assertFalse((Path(s.folder) / b.name).exists())
        self.assertTrue((Path(s.folder) / a.name).exists())

    def test_the_use_is_kept_across_a_restart(self):
        s = self.store(budget=3 * MIB)
        a = self.add(s, qps.PARK, range(100, 120), pad=MIB)
        b = self.add(s, qps.PARK, range(200, 220), pad=MIB)
        s.used(a)
        again = self.store(budget=3 * MIB)
        again.load(StrataEngine.slot_file_ids, 4096)
        self.assertGreater(again.entries[a.name].used, again.entries[b.name].used)

    def test_a_file_larger_than_the_whole_budget_is_not_kept(self):
        s = self.store(budget=MIB)
        self.assertIsNone(self.add(s, qps.PARK, range(100, 120), pad=2 * MIB))
        self.assertEqual((s.entries, os.listdir(s.folder)), ({}, []))

    def test_a_park_replaces_the_parks_it_continues_but_never_a_prefix(self):
        s = self.store()
        prefix = self.add(s, qps.PREFIX, range(100, 120))
        old = self.add(s, qps.PARK, range(100, 130))
        other = self.add(s, qps.PARK, range(500, 520))
        new = self.add(s, qps.PARK, range(100, 150))
        self.assertEqual(sorted(s.entries), sorted([prefix.name, other.name, new.name]))
        self.assertFalse((Path(s.folder) / old.name).exists())

    def test_the_disk_floor_and_the_budget_decide_whether_a_save_is_made(self):
        s = self.store(budget=10 * MIB, free_floor=50 * MIB)
        self.assertIsNone(s.room_for(100))                       # nothing stored yet: the size of a file is not known
        self.add(s, qps.PARK, range(100, 120), pad=MIB)          # about 1 MiB for 20 ids
        self.assertIsNone(s.room_for(20))
        self.assertIn("more than the whole budget", s.room_for(2_000_000))
        self.free = 52 * MIB
        self.assertIsNone(s.room_for(20))
        self.free = 50 * MIB
        self.assertIn("below 50 MiB", s.room_for(20))
        self.free = 0
        self.assertIn("below", s.room_for(1))

    def test_covers_and_holds_exactly(self):
        s = self.store()
        self.add(s, qps.PARK, range(100, 130))
        self.assertTrue(s.covers(range(100, 130)))
        self.assertTrue(s.covers(range(100, 110)))
        self.assertFalse(s.covers(range(100, 131)))
        self.assertFalse(s.covers([5, 6]))
        self.assertTrue(s.holds_exactly(range(100, 130)))
        self.assertFalse(s.holds_exactly(range(100, 110)))

    def test_the_store_is_off_unless_its_variable_is_above_zero(self):
        for env in ({}, {qps.ENV_BUDGET: ""}, {qps.ENV_BUDGET: "0"}, {qps.ENV_BUDGET: "-5"}, {qps.ENV_BUDGET: "lots"}):
            self.assertIsNone(qps.PromptStore.from_environment(str(self.root), env), env)
            self.assertEqual(qps.budget_mib(env), 0)
        self.assertIsNone(qps.PromptStore.from_environment(None, {qps.ENV_BUDGET: "512"}))             # no slot save path: no folder
        s = qps.PromptStore.from_environment(str(self.root), {qps.ENV_BUDGET: "512"})
        self.assertEqual((s.folder, s.budget, s.free_floor), (str(self.root / "store"), 512 * MIB, 4096 * MIB))
        s = qps.PromptStore.from_environment(str(self.root), {qps.ENV_BUDGET: "512", qps.ENV_FLOOR: "10"})
        self.assertEqual(s.free_floor, 10 * MIB)


class Pool(unittest.TestCase):
    """The model of the engine's prompt-end checkpoint pool (q4_serve.hpp): a checkpoint is the whole prompt it was made at, used only by a longer prompt that starts with all of it."""

    @staticmethod
    def ids(n, start=0):
        return list(range(start, start + n))

    def test_the_pool_is_off_unless_the_engines_variable_is_set_and_its_size_is_one_to_eight(self):
        on = {qps.ENV_CKPT: "1"}
        self.assertEqual([qps.checkpoint_slots(e) for e in ({}, {qps.ENV_CKPT: "0"}, {qps.ENV_CKPT: "off"})], [0, 0, 0])
        self.assertEqual(qps.checkpoint_slots(on), 4)
        for given, slots in (("1", 1), ("8", 8), ("3x", 3), ("0", 4), ("9", 4), ("-2", 4), ("many", 4), ("", 4)):
            self.assertEqual(qps.checkpoint_slots({**on, qps.ENV_CKPT_SLOTS: given}), slots, given)

    def test_only_a_checkpoint_the_prompt_continues_in_full_is_reached(self):
        system, other = self.ids(100), self.ids(100, 5000)
        pool = [system, other, system + self.ids(50, 9000)]
        self.assertEqual(qps.pool_reach(pool, system + [7] * 10), 100)
        self.assertEqual(qps.pool_reach(pool, system + self.ids(50, 9000) + [7]), 150)
        self.assertEqual(qps.pool_reach(pool, system), 0)                                  # the prompt itself: its end is not before its end
        self.assertEqual(qps.pool_reach(pool, system[:-1] + [7, 8]), 0)                    # diverges one before the checkpoint's end
        self.assertEqual(qps.pool_reach([], system), 0)

    def test_a_prompt_that_continues_the_conversation_the_engine_holds_leaves_the_pool(self):
        held, system = self.ids(300), self.ids(100)
        pool = [system, held]
        self.assertEqual(qps.pool_start(pool, held[:-1] + [7] * 20, held), pool)           # (the engine fed all but the last of what it holds)
        self.assertEqual(qps.pool_start(pool, held + [7] * 20, held), pool)
        self.assertEqual(qps.pool_start([system, held, held + [1] * 40], held + [7] * 20, held), [system, held])   # a checkpoint at or past the prompt's length goes

    def test_a_prompt_that_leaves_the_conversation_resumes_from_the_longest_checkpoint_and_drops_the_longer_ones(self):
        system = self.ids(100)
        mine = system + self.ids(100, 1000)
        theirs = system + self.ids(300, 2000)
        pool = [system, mine, theirs]
        self.assertEqual(qps.pool_start(pool, system + [7] * 30, theirs), [system])
        self.assertEqual(qps.pool_start(pool, mine + [7] * 30, theirs), [system, mine])

    def test_a_prompt_no_checkpoint_continues_empties_the_pool(self):
        system = self.ids(100)
        pool = [system, system + [1] * 80]
        self.assertEqual(qps.pool_start(pool, self.ids(100, 7000), system + [1] * 80), [])
        self.assertEqual(qps.pool_start(pool, self.ids(100, 7000), None), [])
        self.assertEqual(qps.pool_start(pool, system, None), [])                           # the same prompt again: its own checkpoint is no use to it

    def test_the_engine_makes_a_checkpoint_at_the_end_of_a_prompt_of_64_or_more_and_the_oldest_goes_when_the_pool_is_full(self):
        pool = []
        for n in range(1, 7):
            pool = qps.pool_end(pool, self.ids(100 + n), 4)
        self.assertEqual([len(c) for c in pool], [103, 104, 105, 106])
        self.assertEqual(qps.pool_end(pool, self.ids(63), 4), pool)
        self.assertEqual([len(c) for c in qps.pool_end(pool, self.ids(64), 4)], [104, 105, 106, 64])
        self.assertEqual(qps.pool_end(pool, self.ids(200), 0), pool)


class Seal(unittest.TestCase):
    """StrataEngine._q4s_pool_seal: the engine's own checkpoint is added once it has read the prompt, unless it resumed less than the prompt store counted on."""

    def engine(self, reused, expect):
        eng = StrataEngine.__new__(StrataEngine)
        eng.proc, eng.reused = object(), reused
        eng.q4s_pool = (eng.proc, [list(range(100))])
        eng.q4s_pool_pending = (list(range(200)), expect, 4)
        return eng

    def test_the_prompts_checkpoint_is_added_when_the_engine_resumed_what_was_counted_on(self):
        eng = self.engine(100, 100)
        eng._q4s_pool_seal(eng.proc)
        self.assertEqual([len(c) for c in eng.q4s_pool[1]], [100, 200])
        eng._q4s_pool_seal(eng.proc)                                                # (once)
        self.assertEqual(len(eng.q4s_pool[1]), 2)

    def test_the_pool_is_not_known_when_the_engine_resumed_less_than_was_counted_on(self):
        eng = self.engine(0, 100)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            eng._q4s_pool_seal(eng.proc)
        self.assertIsNone(eng.q4s_pool)
        self.assertEqual(eng.q4s_pool_reach(list(range(500))), 0)
        self.assertIn("prompt store: the engine resumed 0 tokens where its checkpoints were counted to give 100", out.getvalue())


SYSTEM = "You are a coding agent. " * 56                    # about 1,300 ids with the small byte-level tokenizer: past the store's minimum
STORE_ENV = {"STRATA_QWEN4_REUSE": "1", qps.ENV_BUDGET: "512", qps.ENV_FLOOR: "0", "Q4S_MOCK_SLOT_FILES": "1"}
THINK = "I think.</think>ok<|im_end|>"


class Hook(unittest.TestCase):
    """Service._prompt_store_step on the mock engine: every request goes through the server's HTTP lines, the engine's lines are read back from its record."""

    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)
        self.slots = self.tmp / "slots"
        self.started = []

    def start(self, name, scripts=(THINK,), env=None):
        (self.tmp / name).mkdir()
        h = Harness(self.tmp / name, list(scripts), env={**STORE_ENV, **(env or {})}, cfg_extra={"slot_save_path": str(self.slots)})
        h.__enter__()
        self.addCleanup(h.__exit__, None, None, None)
        return h

    def chat(self, h, messages):
        return post_json(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": SYSTEM}, *messages], "max_tokens": 16, "reasoning_effort": "high"})

    @staticmethod
    def cached(out):
        return out["usage"]["prompt_tokens_details"]["cached_tokens"]

    @staticmethod
    def lines(h):
        path = h.record_path.with_name(h.record_path.name + ".slots")
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def files(self):
        return sorted(os.listdir(self.slots / "store")) if (self.slots / "store").exists() else []

    def ids(self, name):
        return StrataEngine.slot_file_ids(str(self.slots / "store" / name), 32768)

    def a(self, n, reply=None):
        history = []
        for i in range(1, n):
            history += [{"role": "user", "content": f"A {i}"}, {"role": "assistant", "content": "ok"}]
        return [*history, {"role": "user", "content": f"A {n}"}]

    def test_a_conversation_the_engine_left_is_restored_and_the_system_turn_is_read_once(self):
        h = self.start("one")
        first = self.chat(h, self.a(1))                                           # nothing held, nothing stored: the system turn is read on its own, saved, and the request goes on from it
        gens = h.gen_ids()
        self.assertEqual(len(gens), 2)                                            # GEN 0 <system turn>, then the request
        boundary = len(gens[0])
        self.assertTrue(h.tok.decode(gens[0]).endswith("<|im_end|>\n"))
        self.assertEqual(gens[1][:boundary], gens[0])
        self.assertEqual([k for k in h.gens()[0][0]], [])                         # the engine takes no prefill key: GEN 0 <ids>
        self.assertEqual(self.cached(first), boundary)                            # RESUMEd at the boundary
        self.assertEqual(self.lines(h), [f"SAVE {self.files()[0]}"])
        self.assertTrue(self.files()[0].startswith("prefix-"))
        self.assertEqual(self.ids(self.files()[0]), gens[0])

        second = self.chat(h, [{"role": "user", "content": "B 1"}])               # another conversation, the same system turn: A is parked, the system turn restored, B resumes at the boundary
        self.assertEqual(self.cached(second), boundary)
        self.assertEqual(len(h.gen_ids()), 3)                                     # no GEN 0 again
        self.assertEqual([l.split(" ")[0] for l in self.lines(h)], ["SAVE", "SAVE", "RESTORE"])
        self.assertEqual(sorted(f.split("-")[0] for f in self.files()), ["park", "prefix"])
        park = next(f for f in self.files() if f.startswith("park-"))
        held = gens[1] + h.tok.encode(THINK, parse_special=True)[:-1]             # what the engine fed of A 1: its last token never
        self.assertEqual(self.ids(park), held)

        third = self.chat(h, self.a(2))                                           # back to A, which the client sends without its reasoning: its file is restored and the history continues it
        self.assertEqual(self.cached(third), len(held))
        self.assertEqual(h.gen_ids()[3][:len(held)], held)
        self.assertEqual([l.split(" ")[0] for l in self.lines(h)][3:], ["SAVE", "RESTORE"])
        self.assertEqual(sorted(f.split("-")[0] for f in self.files()), ["park", "park", "prefix"])

        fourth = self.chat(h, self.a(3))                                          # the engine holds it: nothing is saved or restored
        self.assertGreater(self.cached(fourth), len(held))
        self.assertEqual(len(self.lines(h)), 5)

    def test_a_request_the_engine_resumes_from_its_checkpoint_is_not_restored_to_a_shorter_file(self):
        h = self.start("one", env={"STRATA_Q4_PROMPT_CKPT": "1"})
        first = self.chat(h, self.a(1))
        boundary = self.cached(first)                                             # the system turn's file stands: the first request resumed from it
        verbs = lambda: [l.split(" ")[0] for l in self.lines(h)]                  # noqa: E731
        self.assertEqual(verbs(), ["SAVE"])
        again = self.chat(h, self.a(1))                                           # the same request sent again: its own prompt-end checkpoint is no use to it, the one the system turn's read left is, as long as the file
        self.assertEqual(self.cached(again), boundary)
        self.assertNotIn("RESTORE", verbs())
        changed = self.chat(h, [{"role": "user", "content": "A 1, changed"}])     # the last turn changed: the same checkpoint
        self.assertEqual(self.cached(changed), boundary)
        self.assertNotIn("RESTORE", verbs())

    def test_after_a_restart_two_conversations_taking_turns_resume_from_the_system_turn_and_never_from_the_start(self):
        env = {"STRATA_Q4_PROMPT_CKPT": "1"}
        h = self.start("one", env=env)
        boundary = self.cached(self.chat(h, self.a(1)))
        self.chat(h, [{"role": "user", "content": "B 1"}])
        h2 = self.start("two", env=env)                                           # a new server and engine on the same folder: the engine's pool is empty
        for who in ("A", "B", "A", "B"):
            out = self.chat(h2, self.a(1) if who == "A" else [{"role": "user", "content": "B 1"}])
            self.assertGreaterEqual(self.cached(out), boundary, who)
        self.assertEqual(len(h2.gen_ids()), 4)                                    # no system turn read again

    def test_a_conversation_that_pushes_the_system_turn_out_of_the_engines_pool_does_not_make_the_next_one_read_it_again(self):
        h = self.start("one", env={"STRATA_Q4_PROMPT_CKPT": "1"})
        boundary = self.cached(self.chat(h, self.a(1)))
        for turn in range(2, 7):                                                  # six turns: the engine's four checkpoints are all this conversation's
            self.chat(h, self.a(turn))
        out = self.chat(h, [{"role": "user", "content": "B 1"}])
        self.assertGreaterEqual(self.cached(out), boundary)
        self.assertIn("RESTORE", [l.split(" ")[0] for l in self.lines(h)])

    def test_the_same_request_sent_again_restores_the_system_turn_when_the_engine_has_no_checkpoint_pool(self):
        h = self.start("one")
        first = self.chat(h, self.a(1))
        boundary = self.cached(first)
        again = self.chat(h, self.a(1))                                           # the engine reads a prompt that does not extend what it holds from its start: the file skips more
        self.assertEqual(self.cached(again), boundary)
        self.assertIn("RESTORE", [l.split(" ")[0] for l in self.lines(h)])

    def test_after_a_restart_a_conversation_is_restored_from_its_file(self):
        h = self.start("one")
        self.chat(h, self.a(1))
        self.chat(h, [{"role": "user", "content": "B 1"}])                        # A is parked
        park = next(f for f in self.files() if f.startswith("park-"))
        held = self.ids(park)
        h2 = self.start("two")                                                    # a new server on the same folder: the index is read from the files
        out = self.chat(h2, self.a(2))
        self.assertEqual(self.cached(out), len(held))
        self.assertEqual([l.split(" ")[0] for l in self.lines(h2)], ["RESTORE"])
        self.assertEqual(len(h2.gen_ids()), 1)                                    # no GEN 0: the file covers the system turn too

    def test_a_file_the_engine_refuses_is_deleted_and_the_request_goes_on(self):
        h = self.start("one")
        self.chat(h, self.a(1))
        self.chat(h, [{"role": "user", "content": "B 1"}])
        before = self.files()
        h2 = self.start("two", env={"Q4S_MOCK_REFUSE_RESTORE": "1"})
        out = self.chat(h2, self.a(2))
        self.assertEqual(out["choices"][0]["message"]["content"], "ok")           # the answer still came
        self.assertEqual(self.cached(out), 0)                                     # read in full: the refused file is gone
        self.assertEqual(len(self.files()), len(before) - 1)
        again = self.chat(h2, [{"role": "user", "content": "C 1"}])               # the engine is still up
        self.assertEqual(again["choices"][0]["message"]["content"], "ok")

    def test_the_store_is_off_when_its_variable_is_unset(self):
        h = self.start("one", env={qps.ENV_BUDGET: ""})
        self.chat(h, self.a(1))
        self.chat(h, [{"role": "user", "content": "B 1"}])
        self.assertEqual(self.lines(h), [])
        self.assertEqual(len(h.gen_ids()), 2)
        self.assertFalse((self.slots / "store").exists())

    def test_a_system_turn_under_the_minimum_is_not_stored(self):
        h = self.start("one")
        out = post_json(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "short"}, {"role": "user", "content": "A 1"}], "max_tokens": 16,
                                                           "reasoning_effort": "high"})
        self.assertEqual(self.cached(out), 0)
        self.assertEqual((self.lines(h), len(h.gen_ids())), ([], 1))


if __name__ == "__main__":
    unittest.main()
