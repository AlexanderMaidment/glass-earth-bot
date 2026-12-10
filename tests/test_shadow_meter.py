"""
The shadow's meter (spend.ShadowSpendMeter): the question cap of US$1.50
(rule), checked before every call; no call outside a running question; a
question starts only when its whole cap fits in the run budget, checked and
registered at once; the run budget does not start again at midnight; and
every line goes to the shadow's own log with run mode "shadow", never to
forecasts/spend.jsonl. Amounts and prices are SYNTHETIC unless labelled.

Then the shadow's input bound: the bytes of a text's largest form, at least
what litellm's bundled stand-in tokenizer counts, and each message, tool list
and prompt counted in every rendering.
"""

from support import OfflineTestCase  # isort: skip

import asyncio
import base64
import json
import threading
import unicodedata
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import litellm
from litellm.types.utils import ChatCompletionMessageToolCall, Function

from spend import (
    FORMS,
    MAX_CHAR_BYTES,
    MESSAGE_FRAMING_TOKENS,
    TOOL_PROMPT_TOKENS,
    CallUsage,
    QuestionCapReached,
    QuestionTag,
    ShadowSpendMeter,
    SpendCapReached,
    char_bound,
    current_question,
    max_form_bytes,
    message_bound,
    prompt_bound,
    safe_token_estimate,
    tools_bound,
    worst_case_cached_call_cost,
)

OPUS = "openrouter/anthropic/claude-opus-5.5"
SEARCH = "openrouter/openai/gpt-6-luna:online"
NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)


def tag(n: int) -> QuestionTag:
    return QuestionTag(question_id=7000 + n, post_id=700 + n, url=f"https://www.metaculus.com/questions/{700 + n}/")


class ShadowMeter(OfflineTestCase):
    def meter(self, run_budget="12.00", *, at_once=1, clock=None):
        return ShadowSpendMeter(
            run_budget=Decimal(run_budget),
            log_path=Path("out/spend.jsonl"),
            at_once=at_once,
            clock=clock or (lambda: NOW),
        )

    def lines(self, event=None):
        lines = self.read_jsonl("out/spend.jsonl")
        return [line for line in lines if event is None or line.get("event") == event]

    def test_question_cap_checked_first(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            first = meter.reserve_call(Decimal("1.00"), OPUS, "shadow_research")
            meter.settle_fixed(first, Decimal("1.00"))
            # The run budget has US$11 left, but the question only US$0.50 of its cap.
            with self.assertRaises(QuestionCapReached) as refused:
                meter.reserve_call(Decimal("0.60"), OPUS, "shadow_research")
            self.assertIn("left of its US$1.5000 cap", str(refused.exception))
            self.assertEqual(meter.question_room(), Decimal("0.50"))
            meter.settle_fixed(meter.reserve_call(Decimal("0.50"), OPUS, "shadow_final"), Decimal("0.40"))
        [refused] = self.lines("call_refused")
        self.assertEqual((refused["question_id"], refused["worst_case_usd"]), (7001, "0.60"))
        self.assertTrue(issubclass(QuestionCapReached, SpendCapReached))

    def test_call_outside_a_question_is_refused(self):
        meter = self.meter("12.00")
        with self.assertRaises(QuestionCapReached):
            meter.reserve_call(Decimal("0.01"), OPUS, "shadow_research")
        with meter.shadow_question(tag(1)):
            pass
        with self.assertRaises(QuestionCapReached):
            meter.reserve_call(Decimal("0.01"), OPUS, "shadow_research")
        self.assertEqual(len(self.lines("call_refused")), 2)
        self.assertEqual(self.lines("model_call"), [])

    def test_shadow_question_checks_and_registers_atomically(self):
        # (c) A run budget of US$12.00 covers 8 questions at US$1.50: of 16
        # threads that try to start at once, exactly 8 start. The barriers'
        # time limits only stop a broken test from hanging.
        meter = self.meter("12.00", at_once=16)
        ready = threading.Barrier(16)
        decided = threading.Barrier(17)
        finished = threading.Event()
        started, refused = [], []

        def start(n):
            ready.wait(timeout=30)
            try:
                with meter.shadow_question(tag(n)):
                    started.append(n)
                    decided.wait(timeout=30)
                    finished.wait(timeout=30)
            except QuestionCapReached:
                refused.append(n)
                decided.wait(timeout=30)

        threads = [threading.Thread(target=start, args=(n,)) for n in range(16)]
        for thread in threads:
            thread.start()
        try:
            decided.wait(timeout=30)
            self.assertEqual((len(started), len(refused)), (8, 8))
            self.assertEqual(meter.questions_running(), 8)
            self.assertEqual(meter.held_worst_case(), Decimal("12.00"))
        finally:
            finished.set()
            for thread in threads:
                thread.join(timeout=30)
        self.assertEqual(meter.questions_running(), 0)

    def test_the_ninth_question_is_refused_by_the_budget_or_by_eight_at_once(self):
        async def hold(meter, n, gate, out):
            try:
                with meter.shadow_question(tag(n)):
                    out.append(n)
                    await gate.wait()
            except QuestionCapReached as error:
                out.append(str(error))

        async def nine(meter):
            gate, out = asyncio.Event(), []
            tasks = [asyncio.ensure_future(hold(meter, n, gate, out)) for n in range(9)]
            for _ in range(5):
                await asyncio.sleep(0)
            gate.set()
            await asyncio.gather(*tasks)
            return out

        by_budget = asyncio.run(nine(self.meter("12.00", at_once=9)))
        self.assertEqual(sum(isinstance(item, int) for item in by_budget), 8)
        self.assertIn("run budget", [item for item in by_budget if isinstance(item, str)][0])
        at_once = asyncio.run(nine(self.meter("13.50", at_once=8)))
        self.assertEqual(sum(isinstance(item, int) for item in at_once), 8)
        self.assertIn("at once", [item for item in at_once if isinstance(item, str)][0])

    def test_refresh_day_does_not_reset_at_midnight(self):
        moment = [datetime(2026, 12, 14, 23, 59, 30, tzinfo=timezone.utc)]
        meter = self.meter("3.00", at_once=2, clock=lambda: moment[0])
        with meter.shadow_question(tag(1)):
            meter.settle_fixed(meter.reserve_call(Decimal("1.40"), OPUS, "shadow_research"), Decimal("1.40"))
        moment[0] += timedelta(minutes=1)
        meter.refresh_day()
        self.assertEqual(meter.spent_today, Decimal("1.40"))
        # US$1.60 is left of the US$3.00 budget: one more question, not two.
        with meter.shadow_question(tag(2)):
            token = current_question.set(None)
            try:
                with self.assertRaises(QuestionCapReached) as refused:
                    with meter.shadow_question(tag(3)):
                        pass
            finally:
                current_question.reset(token)
        self.assertIn("run budget", str(refused.exception))

    def test_worst_case_cached_call_cost(self):
        # (c) Opus: 10,000 tokens in at 1.25 x US$4 a million, 6,000 out at US$20 a million.
        self.assertEqual(worst_case_cached_call_cost(OPUS, 10_000, 6_000), Decimal("0.17"))
        # (c) The final turn's worst case: 13,000 in and 10,000 out.
        self.assertEqual(worst_case_cached_call_cost(OPUS, 13_000, 10_000), Decimal("0.265"))
        # A search model adds its searches.
        with_searches = worst_case_cached_call_cost(SEARCH, 1_000, 1_000, max_searches=5)
        self.assertGreater(with_searches, worst_case_cached_call_cost(SEARCH, 1_000, 1_000))

    def test_safe_token_estimate_over_estimates(self):
        english = "SYNTHETIC research notes about a resolution source and its latest value. " * 40
        # English runs near 4 characters a token; the estimate counts 3.
        self.assertGreaterEqual(safe_token_estimate(english), len(english) // 3 + 50)
        self.assertGreater(safe_token_estimate(english), len(english) // 4)
        # Every character outside ASCII counts as a whole token.
        other = "合成的研究笔记" * 100
        self.assertEqual(safe_token_estimate(other), len(other) + 50)
        self.assertEqual(safe_token_estimate(""), 50)

    def test_settle_fixed_books_the_price(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            reservation = meter.reserve_call(Decimal("0.0576"), SEARCH, "shadow_search")
            self.assertEqual(meter.question_room(), Decimal("1.4424"))
            meter.settle_fixed(reservation, Decimal("0.02"))
            self.assertEqual(meter.question_room(), Decimal("1.48"))
            with self.assertRaises(ValueError):
                meter.settle_fixed(meter.reserve_call(Decimal("0.01"), SEARCH, "shadow_search"), Decimal("-1"))
        [line] = [line for line in self.lines("model_call") if line["cost_usd"] == "0.02"]
        self.assertEqual((line["cost_source"], line["cap_basis_usd"], line["worst_case_usd"]),
                         ("fixed_price", "0.02", "0.0576"))

    def test_settle_without_a_reported_cost_counts_cache_writes(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            reservation = meter.reserve_call(Decimal("0.20"), OPUS, "shadow_research")
            cost = meter.settle(reservation, CallUsage(prompt_tokens=10_000, completion_tokens=1_000,
                                                       cached_prompt_tokens=4_000, reported_cost=None))
        # (c) 6,000 uncached at 1.25 x US$4 a million, 4,000 cached at US$0.20 a million, 1,000 out at US$20 a million.
        self.assertEqual(cost, Decimal("0.0508"))
        [line] = self.lines("model_call")
        self.assertEqual(line["cost_source"], "calculated_as_cache_writes")

    def test_question_room_and_held_worst_case(self):
        meter = self.meter("12.00", at_once=2)
        self.assertEqual(meter.question_room(), Decimal("0"))
        with meter.shadow_question(tag(1)):
            self.assertEqual(meter.question_room(), Decimal("1.50"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.50"))
            reservation = meter.reserve_call(Decimal("0.30"), OPUS, "shadow_research")
            self.assertEqual(meter.question_room(), Decimal("1.20"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.20"))
            meter.settle_fixed(reservation, Decimal("0.10"))
            self.assertEqual(meter.question_room(), Decimal("1.40"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.40"))
            token = current_question.set(None)
            try:
                with meter.shadow_question(tag(2)):
                    self.assertEqual(meter.question_room(), Decimal("1.50"))
                    self.assertEqual(meter.held_worst_case(), Decimal("2.90"))
            finally:
                current_question.reset(token)
            self.assertEqual(current_question.get(), tag(1))
        self.assertEqual(meter.held_worst_case(), Decimal("0"))

    def test_unbilled_worst_case_counts_calls_in_flight(self):
        meter = self.meter("12.00", at_once=2)
        with meter.shadow_question(tag(1)):
            self.assertEqual(meter.unbilled_worst_case(), Decimal("1.50"))
            reservation = meter.reserve_call(Decimal("0.30"), OPUS, "shadow_research")
            # (c) 1.20 held and 0.30 in flight: neither is billed yet.
            self.assertEqual((meter.held_worst_case(), meter.unbilled_worst_case()),
                             (Decimal("1.20"), Decimal("1.50")))
            meter.settle_fixed(reservation, Decimal("0.10"))
            # (c) The 0.10 booked is billed; 1.40 may still be.
            self.assertEqual(meter.unbilled_worst_case(), Decimal("1.40"))
        self.assertEqual(meter.unbilled_worst_case(), Decimal("0"))

    def test_logs_run_mode_shadow_to_its_own_file(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            meter.settle_fixed(meter.reserve_call(Decimal("0.05"), OPUS, "shadow_research"), Decimal("0.01"))
        lines = self.lines()
        self.assertTrue(lines)
        self.assertEqual({line["run_mode"] for line in lines}, {"shadow"})
        self.assertEqual({line["daily_cap_usd"] for line in lines}, {"12.00"})
        self.assertFalse(Path("forecasts/spend.jsonl").exists())
        self.assertEqual(meter.read_paths, [Path("out/spend.jsonl")])
        self.assertTrue(meter.is_side_run)


# ---------------------------------------------------------------- the input bound

# Texts a tokenizer may count high on (generated, SYNTHETIC): scripts, symbols, codes and the characters whose
# normal forms grow most.
STAND_IN_SAMPLES = {
    "600 CJK characters": "".join(chr(0x4E00 + (i * 97) % 20000) for i in range(600)),
    "CJK extension B": "".join(chr(0x20000 + (i * 131) % 40000) for i in range(600)),
    "emoji": "".join(chr(0x1F300 + (i * 7) % 700) for i in range(600)),
    "base64": base64.b64encode(bytes((i * 37 + 11) % 256 for i in range(3000))).decode("ascii"),
    "hex": "".join(f"{(i * 2654435761) % 2**32:08x}" for i in range(200)),
    "punctuation runs": "|-|+|=|~|^|" * 150,
    "U+FDFA alone": "\ufdfa" * 300,
    "U+FDFA spaced": " \ufdfa" * 200,
    "U+1E9B with U+0323": "\u1e9b\u0323" * 300,
    "Hangul syllables": "".join(chr(0xAC00 + (i * 53) % 11172) for i in range(600)),
    "Hangul jamo": "".join(chr(0x1100 + i % 19) + chr(0x1161 + i % 21) for i in range(600)),
    "combining marks": "a" + "".join(chr(0x0300 + i % 112) for i in range(600)),
    "stacked accents": "e\u0301\u0323" * 400,
    "ligatures": "\ufb01\ufb02\ufb03\ufb04" * 300,
    "full-width letters": "\uff55\uff53\uff45\uff52:\n" * 300,
    "spaces": " " * 5000,
    "English": "The SYNTHETIC wheat harvest rose four percent in 2026, and stocks stood at 42 million tonnes. " * 40,
}


class ByteBound(OfflineTestCase):
    def test_max_form_bytes_takes_the_longest_form(self):
        # (c) U+FDFA is 18 characters in NFKD (33 bytes), U+1D160 three 4-byte characters in NFD, U+3300 five
        # 3-byte characters in NFKD, U+AC00 two 3-byte jamo in NFD, and a lone surrogate 3 bytes as
        # "surrogatepass" writes it.
        self.assertEqual([char_bound(c) for c in "\ufdfa\U0001d160\u3300\uac00\ud800"], [33, 12, 15, 6, 3])
        self.assertEqual(max_form_bytes("SYNTHETIC ascii"), 15)
        self.assertEqual(max_form_bytes("a\ufdfa\u3300"), 49)  # (c) 1 + 33 + 15
        # Every code point, through unicodedata here and not char_bound's cache: none takes more than
        # MAX_CHAR_BYTES in any form, and one takes that many. Composing a canonical pair never adds bytes
        # (Hangul syllables, which decomposition() leaves out, compose two or three 3-byte jamo into 3 bytes), so
        # M bounds the composed forms of a whole text too.
        largest = gain = 0
        for code in range(0x110000):
            character = chr(code)
            size = len(character.encode("utf-8", "surrogatepass"))
            for form in FORMS:
                if not unicodedata.is_normalized(form, character):
                    size = max(size, len(unicodedata.normalize(form, character).encode("utf-8", "surrogatepass")))
            largest = max(largest, size)
            parts = unicodedata.decomposition(character).split()
            if len(parts) == 2 and not parts[0].startswith("<"):
                pair = "".join(chr(int(part, 16)) for part in parts)
                if unicodedata.normalize("NFC", pair) == character:
                    gain = max(gain, len(character.encode("utf-8")) - len(pair.encode("utf-8")))
        self.assertEqual(largest, MAX_CHAR_BYTES)
        self.assertLessEqual(gain, 0)
        for text in ("e\u0301\u0323" * 5, "\u1100\u1161\u11a8" * 5, "\u212b\u0344\u1e9b\u0323",
                     "\ufdfa \u3300 SYNTHETIC"):
            for form in FORMS:
                self.assertGreaterEqual(max_form_bytes(text), len(unicodedata.normalize(form, text).encode("utf-8")))

    def test_byte_bound_is_at_least_the_stand_in_count(self):
        # The stand-in: litellm's bundled tokenizer for earlier Claude models, read offline through tokenizers
        # (both in uv.lock). The loop model's own tokenizer is not public. A missing file fails the test.
        from tokenizers import Tokenizer

        path = Path(litellm.__file__).parent / "litellm_core_utils" / "tokenizers" / "anthropic_tokenizer.json"
        self.assertTrue(path.is_file(), f"litellm's bundled tokenizer is missing: {path}")
        tokenizer = Tokenizer.from_str(path.read_text(encoding="utf-8"))
        for name, text in STAND_IN_SAMPLES.items():
            with self.subTest(name):
                self.assertGreaterEqual(max_form_bytes(text), len(tokenizer.encode(text).ids))

    def test_message_and_prompt_bounds_count_every_rendering(self):
        arguments = json.dumps({"query": "\ufdfa\ufdfa \u5408\u6210\u7684\u7814\u7a76"}, ensure_ascii=False)
        escaped = json.dumps(arguments, ensure_ascii=True)
        # (c) Escaped, a CJK character takes 6 bytes against its 3 in UTF-8, so the escaped arguments are longer.
        self.assertGreater(len(escaped), len(arguments.encode("utf-8")))
        call = {"id": "call_1", "type": "function", "function": {"name": "search_web", "arguments": arguments}}
        message = {"role": "assistant", "content": "SYNTHETIC notes.", "tool_calls": [call]}
        expected = max_form_bytes(json.dumps(message, ensure_ascii=False)) + len(escaped) + MESSAGE_FRAMING_TOKENS
        self.assertEqual(message_bound(message), expected)
        user = {"role": "user", "content": "SYNTHETIC brief."}
        self.assertEqual(message_bound(user), len(json.dumps(user)) + MESSAGE_FRAMING_TOKENS)
        # Tool calls as litellm's own objects count their arguments again too.
        as_objects = {**message, "tool_calls": [ChatCompletionMessageToolCall(
            id="call_1", type="function", function=Function(name="search_web", arguments=arguments))]}
        self.assertGreaterEqual(message_bound(as_objects),
                                max_form_bytes(arguments) + len(escaped) + MESSAGE_FRAMING_TOKENS)

        def schema(name: str, description: str) -> dict:
            properties = {"query": {"type": "string", "description": description}}
            parameters = {"type": "object", "properties": properties, "required": ["query"]}
            function = {"name": name, "description": description, "parameters": parameters}
            return {"type": "function", "function": function}

        for schemas in ([schema("search_web", "SYNTHETIC: \u5408\u6210\u7684\u641c\u7d22")],
                        [schema("search_web", "SYNTHETIC \ufdfa"), schema("fetch_page", "SYNTHETIC page")]):
            raw, ascii_json = json.dumps(schemas, ensure_ascii=False), json.dumps(schemas, ensure_ascii=True)
            framing = MESSAGE_FRAMING_TOKENS * len(schemas) + TOOL_PROMPT_TOKENS
            self.assertEqual(tools_bound(schemas), max(max_form_bytes(raw), len(ascii_json)) + framing)
            self.assertGreaterEqual(tools_bound(schemas), len(ascii_json) + framing)
        # (c) CJK escapes longer than its bytes; U+FDFA is longer in NFKD than escaped: the bound takes each.
        cjk = [schema("search_web", "SYNTHETIC: \u5408\u6210\u7684\u641c\u7d22")]
        self.assertEqual(tools_bound(cjk), len(json.dumps(cjk)) + MESSAGE_FRAMING_TOKENS + TOOL_PROMPT_TOKENS)
        fdfa = [schema("search_web", "SYNTHETIC \ufdfa")]
        largest = max_form_bytes(json.dumps(fdfa, ensure_ascii=False))
        self.assertGreater(largest, len(json.dumps(fdfa)))
        self.assertEqual(tools_bound(fdfa), largest + MESSAGE_FRAMING_TOKENS + TOOL_PROMPT_TOKENS)
        self.assertEqual(tools_bound([]), 0)
        # (c) 330 bytes of U+FDFA in NFKD, 2 quotes and 2 framings: 372, where the escaped text takes 62 bytes.
        self.assertEqual(prompt_bound("\ufdfa" * 10), 372)
        self.assertEqual(len(json.dumps("\ufdfa" * 10)), 62)
        messages = [{"role": "system", "content": "SYNTHETIC parse rules."},
                    {"role": "user", "content": "\u5408\u6210" * 50}]
        self.assertEqual(prompt_bound(messages),
                         max_form_bytes(json.dumps(messages, ensure_ascii=False)) + 3 * MESSAGE_FRAMING_TOKENS)
        self.assertGreaterEqual(prompt_bound(messages), sum(message_bound(m) for m in messages))


if __name__ == "__main__":
    unittest.main()
