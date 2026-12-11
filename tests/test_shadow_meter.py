"""
The shadow's meter (spend.ShadowSpendMeter): the question cap of US$1.50
(rule), checked before every call; no call outside a running question; a
question starts only when its whole cap fits in the run budget, checked and
registered at once; the run budget does not start again at midnight; and
every line goes to the shadow's own log with run mode "shadow", never to
forecasts/spend.jsonl. Amounts and prices are SYNTHETIC unless labelled.

Then the shadow's input bound: the bytes of a text's largest form, at least
what litellm's bundled stand-in tokenizer counts; each message, tool list and
prompt counted in every rendering; and measured_input, which gives the input
count the provider reported only when the cost shows what it holds, and never
counts under the true input outside the cases its docstring states.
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
from litellm import ModelResponse
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message, Usage

from spend import (
    CACHE_WRITE_SHARE,
    FORMS,
    MAX_CHAR_BYTES,
    MESSAGE_FRAMING_TOKENS,
    TOOL_PROMPT_TOKENS,
    ZERO,
    CallUsage,
    QuestionCapReached,
    QuestionTag,
    ShadowSpendMeter,
    SpendCapReached,
    char_bound,
    current_question,
    g3_bytes,
    max_form_bytes,
    measured_input,
    message_bound,
    price_for,
    prompt_bound,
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

    def test_a_failed_call_never_rests_the_loop_model_in_a_run_of_one_question(self):
        """
        The live meter rests a model whose last call failed once failed calls have booked a quarter of the cap.
        The shadow's cap is the run budget: US$1.50 for a run of one question, so a quarter is US$0.375 (c). One
        failed call of US$0.42 (SYNTHETIC) passes it. The shadow has no rest, so the retry and the forecast are
        still made. The failed calls are booked whole, and the question cap still refuses what does not fit.
        """
        meter = self.meter("1.50")
        with meter.shadow_question(tag(1)):
            meter.settle_failed(meter.reserve_call(Decimal("0.42"), OPUS, "shadow_research"), "StatusError")
            self.assertIsNone(meter.rest_state(OPUS))
            self.assertFalse(meter.is_rested(OPUS))
            meter.settle_failed(meter.reserve_call(Decimal("0.42"), OPUS, "shadow_research"), "StatusError")
            meter.settle_fixed(meter.reserve_call(Decimal("0.45"), OPUS, "shadow_final"), Decimal("0.30"))
            self.assertEqual(meter.question_room(), Decimal("0.36"))
            with self.assertRaises(QuestionCapReached):
                meter.reserve_call(Decimal("0.40"), OPUS, "shadow_final")
        self.assertEqual(self.lines("call_rested"), [])
        self.assertEqual([line["outcome"][:6] for line in self.lines("model_call")], ["failed", "failed", "ok"])
        self.assertEqual(meter.failed_today, Decimal("0.84"))

    def test_failed_calls_of_some_questions_never_refuse_the_calls_of_the_others(self):
        # (c) 8 failed calls of US$0.42 (SYNTHETIC) book US$3.36, past a quarter of a US$12.00 run budget
        # (US$3.00), and the model's last call failed. The next question's first call is still made.
        meter = self.meter("12.00", at_once=8)
        for n in range(1, 9):
            with meter.shadow_question(tag(n)):
                meter.settle_failed(meter.reserve_call(Decimal("0.42"), OPUS, "shadow_research"), "ModelTimedOut")
        self.assertEqual(meter.failed_today, Decimal("3.36"))
        with meter.shadow_question(tag(9)):
            self.assertIsNone(meter.rest_state(OPUS))
            meter.settle_fixed(meter.reserve_call(Decimal("0.42"), OPUS, "shadow_research"), Decimal("0.10"))
        self.assertEqual(self.lines("call_rested"), [])
        self.assertEqual(len(self.lines("model_call")), 9)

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

    def test_settle_without_a_reported_cost_books_the_reservation(self):
        """
        M5: a cost worked out from the tokens holds only when P counts the reads and writes. With P 1,000 and
        40,000 read (SYNTHETIC), P holding neither, it would book US$0.048 against a true US$0.077 or so (c). So
        with no reported cost a call books its reservation, its worst case, as unknown, however P is counted.
        """
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            for usage, room in ((CallUsage(10_000, 1_000, 4_000, None), Decimal("1.30")),
                                (CallUsage(1_000, 2_000, 40_000, None), Decimal("1.10"))):
                reservation = meter.reserve_call(Decimal("0.20"), OPUS, "shadow_research")
                self.assertIsNone(meter.settle(reservation, usage))
                self.assertEqual(meter.question_room(), room)
        lines = self.lines("model_call")
        self.assertEqual([(line["cost_source"], line["cost_usd"], Decimal(line["cap_basis_usd"])) for line in lines],
                         [("unknown", "Unknown", Decimal("0.20"))] * 2)

    def test_settle_books_a_cost_that_is_not_a_finite_amount_as_unknown(self):
        """
        M3: a reported cost of NaN, infinity or under zero (SYNTHETIC) books the reservation as unknown: the
        question's room stays a number, the next question starts, and the spend line carries no NaN.
        """
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            for number, reported in enumerate(("NaN", "Infinity", "-0.5"), start=1):
                with self.subTest(reported=reported):
                    reservation = meter.reserve_call(Decimal("0.20"), OPUS, "shadow_research")
                    usage = CallUsage(120, 30, None, Decimal(reported))
                    self.assertIsNone(meter.settle(reservation, usage))
                    self.assertEqual(meter.question_room(), Decimal("1.50") - number * Decimal("0.20"))
        with meter.shadow_question(tag(2)):
            self.assertEqual(meter.question_room(), Decimal("1.50"))
        self.assertEqual(meter.spent_this_run, Decimal("0.60"))
        lines = self.lines("model_call")
        self.assertEqual([(line["cost_source"], line["cost_usd"], Decimal(line["cap_basis_usd"])) for line in lines],
                         [("unknown", "Unknown", Decimal("0.20"))] * 3)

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

# (rule) Opus list prices a token (spend.MODEL_PRICES): input i, output o, cache read r. A cache write costs
# CACHE_WRITE_SHARE times i.
I, O, R = price_for(OPUS).prompt, price_for(OPUS).completion, price_for(OPUS).cache_read
# What the reported prompt count P may hold besides the uncached tokens: the reads and the writes (OpenRouter's
# convention), neither, the writes only, or the reads only.
CONVENTIONS = ("inclusive", "exclusive", "mixed", "reverse")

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


def reported_prompt(convention: str, uncached: int, cached: int, written: int) -> int:
    """P under a convention (CONVENTIONS)."""
    held = {"inclusive": cached + written, "exclusive": 0, "mixed": written, "reverse": cached}[convention]
    return uncached + held


def list_cost(uncached: int, cached: int, written: int, completion: int, read_price: Decimal = R) -> Decimal:
    """(c) What OpenRouter bills for these tokens at Opus list prices, the reads at read_price."""
    return (Decimal(uncached) * I + Decimal(cached) * read_price + Decimal(written) * I * CACHE_WRITE_SHARE
            + Decimal(completion) * O)


def openrouter_response(prompt: int, cached: int | None, written: int | None, completion: int,
                        cost: Decimal | None) -> ModelResponse:
    """
    A response as litellm builds one from OpenRouter's body: Usage(**body["usage"]) with prompt_tokens_details
    holding cached_tokens and cache_write_tokens (a None leaves the key out, and the field then reads as None;
    litellm's PromptTokensDetailsWrapper keeps cache_write_tokens and copies it to cache_creation_tokens), and
    the cost as a float where litellm's OpenRouter transform puts it, _hidden_params["additional_headers"]
    ["llm_provider-x-litellm-response-cost"], which usage_from_response reads (a None leaves it out).
    """
    details = {name: value for name, value in (("cached_tokens", cached), ("cache_write_tokens", written))
               if value is not None}
    usage = Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                  prompt_tokens_details=details or None, cost=None if cost is None else float(cost))
    message = Message(content="SYNTHETIC reply.", role="assistant")
    response = ModelResponse(id="synthetic", model=OPUS, usage=usage,
                             choices=[Choices(finish_reason="stop", index=0, message=message)])
    if cost is not None:
        response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": float(cost)}}
    return response


def read(response: ModelResponse, *, request_bytes: int = 0) -> tuple[int | None, int, str]:
    """
    measured_input for an Opus research call, which sends max_tokens 6,000 (e, LoopLimits.research_max_tokens):
    the count, the reply tokens and the reading (floor_of gives the floor).
    """
    counted, reply, reading, _ = measured_input(response, model=OPUS, max_tokens=6_000, request_bytes=request_bytes)
    return counted, reply, reading


def floor_of(response: ModelResponse, *, request_bytes: int = 0) -> int | None:
    """measured_input's floor for the same call: what the count is surely not under."""
    return measured_input(response, model=OPUS, max_tokens=6_000, request_bytes=request_bytes)[3]


def reported_fields(exact: dict[str, int]) -> list[dict[str, int | None]]:
    """P, c, w and C as they may come back: exact; each under the truth or missing; two under at once."""
    p, cached, written, completion = exact["P"], exact["c"], exact["w"], exact["C"]
    shorter = {
        "P": (p - 1, p - 10, p // 2),
        "c": (cached - 1, cached - 10, cached - 11, cached // 2, 0, cached - 20 * written,
              cached - round(written / 0.95)),
        "w": (written - 1, written // 2, 1, 0),
        "C": (completion // 2, 0),
    }
    variants = [dict(exact)]
    for name, values in shorter.items():
        variants += [{**exact, name: value} for value in sorted(set(values)) if 0 <= value < exact[name]]
        variants.append({**exact, name: None})
    variants.append({**exact, "c": cached // 2, "w": written // 2})
    variants.append({**exact, "w": written // 2, "C": completion // 2})
    return variants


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


class Readings(OfflineTestCase):
    """measured_input on responses built as litellm builds OpenRouter's, at Opus list prices (rule)."""

    # (c) SYNTHETIC: 5,000 uncached, 40,000 read and 5,000 written tokens in, 1,000 out: US$0.073 at list.
    COST = list_cost(5_000, 40_000, 5_000, 1_000)

    def test_reading_i_counts_p_when_p_holds_the_cache(self):
        self.assertEqual(self.COST, Decimal("0.073"))
        self.assertEqual(read(openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST)), (50_000, 1_000, "i"))

    def test_reading_ii_counts_the_sum_when_p_leaves_the_cache_out(self):
        self.assertEqual(read(openrouter_response(5_000, 40_000, 5_000, 1_000, self.COST)), (50_000, 1_000, "ii"))

    def test_an_off_list_read_price_or_a_short_write_count_gives_no_count(self):
        # The spec's reading "iii" (P + w when the reads cost up to half the input price) is left out
        # (measured_input), so reads billed at twice the list price (c: US$0.081 in all) give no count, and the
        # next bound stays on bytes...
        cost = list_cost(5_000, 40_000, 5_000, 1_000, read_price=2 * R)
        self.assertEqual(cost, Decimal("0.081"))
        self.assertEqual(read(openrouter_response(50_000, 40_000, 5_000, 1_000, cost)), (None, 6_000, "none"))
        # ...and so does the case that kept it out: P 45,000 holds the 40,000 reads but not the 5,000 writes,
        # whose count comes back as 1, at list (c: "iii" would count 45,001 against 50,000).
        self.assertEqual(read(openrouter_response(45_000, 40_000, 1, 1_000, self.COST)), (None, 6_000, "none"))

    def test_reading_iv_is_at_least_every_convention_when_writes_are_not_reported(self):
        # 5,000 tokens written and billed at CACHE_WRITE_SHARE times the input price, with the write count 0 or
        # left out. At any read price from 0 (list is 0.05 of the input price, rule), "iv" counts at least the
        # true 50,000 however P holds the reads and writes (c: exactly 50,000 with free reads and P holding
        # neither).
        for read_price in (ZERO, R, I / 2):
            cost = list_cost(5_000, 40_000, 5_000, 1_000, read_price=read_price)
            for convention in CONVENTIONS:
                prompt = reported_prompt(convention, 5_000, 40_000, 5_000)
                for written in (0, None):
                    with self.subTest(read_price=read_price, convention=convention, written=written):
                        counted, reply, reading = read(openrouter_response(prompt, 40_000, written, 1_000, cost))
                        self.assertEqual((reply, reading), (1_000, "iv"))
                        self.assertGreaterEqual(counted, 50_000)

    def test_the_floor_is_the_count_for_i_and_ii_and_at_most_the_truth_for_iv(self):
        """
        M2: the tripwire reads the floor. For "i" and "ii" it is the count; for "iv", which pads, it is the largest
        other reading that fits the cost, else P, which is never over the true input under any convention; with no
        count there is none. SYNTHETIC tokens at Opus list prices (rule).
        """
        self.assertEqual(floor_of(openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST)), 50_000)
        self.assertEqual(floor_of(openrouter_response(5_000, 40_000, 5_000, 1_000, self.COST)), 50_000)
        # Writes left unreported, P holding the reads and writes (OpenRouter's convention): "iv" pads (c: P +
        # 0.24 c + 0.2 w, 60,600), and the floor is P, the true 50,000.
        response = openrouter_response(50_000, 40_000, None, 1_000, self.COST)
        self.assertEqual(read(response), (60_600, 1_000, "iv"))
        self.assertEqual(floor_of(response), 50_000)
        # Every field exact, the whole prefix read and nothing written (a retry after a try that was processed and
        # lost): "i" fits with the true 19,080, and "iv" pads it to 23,660 (c: 3,816 + 763.2 more, rounded up).
        exact = openrouter_response(19_080, 19_080, 0, 1_500, list_cost(0, 19_080, 0, 1_500))
        self.assertEqual(read(exact), (23_660, 1_500, "iv"))
        self.assertEqual(floor_of(exact), 19_080)
        # P leaving the reads out, nothing written: "ii" fits with the true 50,000, and "iv" pads it (c: P + 1.04 c).
        apart = openrouter_response(10_000, 40_000, 0, 1_000, list_cost(10_000, 40_000, 0, 1_000))
        self.assertEqual(read(apart), (51_600, 1_000, "iv"))
        self.assertEqual(floor_of(apart), 50_000)
        # Whenever "iv" counts, under every convention and read price, with the writes unreported, its floor is P or
        # what "i" or "ii" gives, and P is never over the true input. Another reading can fit the cost by
        # coincidence, within half an input price (rule), and then the floor is that reading, as the count was
        # before "iv" existed: with 1 token read and 2 written and P holding both, "ii" counts the read twice (c:
        # 5,004 against the true 5,003) at the list read price and at half the input price.
        over = []
        for read_price in (ZERO, R, I / 2):
            for convention in CONVENTIONS:
                for cached, written in ((40_000, 5_000), (40_000, 0), (0, 5_000), (1, 2)):
                    cost = list_cost(5_000, cached, written, 1_000, read_price=read_price)
                    prompt = reported_prompt(convention, 5_000, cached, written)
                    with self.subTest(read_price=read_price, convention=convention, cached=cached, written=written):
                        response = openrouter_response(prompt, cached, None, 1_000, cost)
                        counted, _, reading = read(response)
                        if reading == "iv":
                            floor = floor_of(response)
                            self.assertIn(floor, (prompt, prompt + cached))
                            self.assertLessEqual(floor, counted)
                            self.assertLessEqual(prompt, 5_000 + cached + written)
                            if floor > 5_000 + cached + written:
                                over.append((read_price, convention, cached, written, floor))
        self.assertEqual(over, [(R, "inclusive", 1, 2, 5_004), (I / 2, "inclusive", 1, 2, 5_004)])
        for no_count in (openrouter_response(50_000, 40_000, 5_000, 1_000, None),
                         openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST * Decimal("0.9"))):
            self.assertEqual(floor_of(no_count), None)
        self.assertEqual(floor_of(openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST),
                                  request_bytes=400_001), None)

    def test_reading_iv_needs_a_cached_count(self):
        # P holds neither (5,000), and neither the writes nor the reads are reported. Were the cached count there
        # but 0, "iv" would count P + w + 0.04 c (c) against a true P + c + w; without one there is no count, and
        # the reply counts at max(C, max_tokens).
        for written in (0, None):
            self.assertEqual(read(openrouter_response(5_000, None, written, 1_000, self.COST)), (None, 6_000, "none"))
        longer = openrouter_response(5_000, None, 0, 8_000, list_cost(5_000, 40_000, 5_000, 8_000))
        self.assertEqual(read(longer), (None, 8_000, "none"))

    def test_no_reading_without_a_matching_cost(self):
        none = (None, 6_000, "none")
        # (c) 10% under list: no reading fits, whether P holds the cache or not. The write count is there, so "iv"
        # cannot fire: it reads any bill as list (OpenRouter bills list, m), and a discount can make it count low.
        for prompt in (50_000, 5_000):
            self.assertEqual(read(openrouter_response(prompt, 40_000, 5_000, 1_000, self.COST * Decimal("0.9"))), none)
        self.assertEqual(read(openrouter_response(50_000, 40_000, 5_000, 1_000, None)), none)
        # A cost that is not a finite number gives no reading, where the sums would raise on it.
        for cost in (float("nan"), float("inf"), float("-inf")):
            for written in (5_000, 0):
                with self.subTest(cost=cost, written=written):
                    response = openrouter_response(50_000, 40_000, written, 1_000, self.COST)
                    response._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] = cost
                    self.assertEqual(read(response), none)
        # A count that is not a whole number from 0. litellm's Usage makes a missing count 0 and True 1 when it
        # is built, so these are set after.
        for field, value in (("prompt_tokens", None), ("prompt_tokens", -1), ("prompt_tokens", True),
                             ("completion_tokens", None), ("completion_tokens", -1), ("completion_tokens", True),
                             ("cached_tokens", -1), ("cached_tokens", True), ("cache_write_tokens", -1),
                             ("cache_write_tokens", True)):
            with self.subTest(field=field, value=value):
                response = openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST)
                details = response.usage.prompt_tokens_details
                setattr(details if field.startswith("cache") else response.usage, field, value)
                self.assertEqual(getattr(details if field.startswith("cache") else response.usage, field), value)
                self.assertEqual(read(response), none)

    def test_g3_drops_a_count_under_one_token_for_8_bytes(self):
        response = openrouter_response(50_000, 40_000, 5_000, 1_000, self.COST)
        # (c) 50,000 tokens at 8 bytes a token: 400,000 bytes. The count stands up to that, not a byte past it.
        self.assertEqual(read(response, request_bytes=400_000), (50_000, 1_000, "i"))
        self.assertEqual(read(response, request_bytes=400_001), (None, 6_000, "g3"))
        mark = {"type": "ephemeral"}
        request = [
            {"role": "system", "content": [{"type": "text", "text": "SYNTHETIC rules.", "cache_control": mark}]},
            {"role": "user", "content": "SYNTHETIC brief: \u5408\u6210\u7684\u95ee\u9898"},
            {"role": "assistant", "content": "SYNTHETIC notes. " * 500, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "search_web", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1",
             "content": [{"type": "text", "text": "SYNTHETIC result \ufdfa", "cache_control": mark}]},
        ]
        # Every message but the assistant's, as sent, in UTF-8.
        sent = json.dumps([request[0], request[1], request[3]], ensure_ascii=False)
        self.assertEqual(g3_bytes(request), len(sent.encode("utf-8")))
        # A prompt count of 0, what litellm's Usage makes of a missing one (m), is no count before G3 is asked (M4).
        empty = openrouter_response(0, 0, 0, 1_000, list_cost(0, 0, 0, 1_000))
        self.assertEqual(read(empty, request_bytes=g3_bytes(request)), (None, 6_000, "none"))

    def test_measured_input_never_counts_under_the_true_input(self):
        # The true input is the uncached, read and written tokens, billed at list (OpenRouter bills list, m). P
        # follows one of the four conventions, and P, c, w and C each come back exact, under the truth or missing
        # (two at once in some cases). Whenever measured_input gives a count, it is at least the true input, but
        # in two kinds of case, which no reading claims (c, from measured_input's sums):
        # - the cached count under the truth (missing counts as 0) while P leaves out the reads or the writes:
        #   the reads missing from every field cost 0.05 of the input price each (rule), so they can hide in the
        #   tolerance, or offset another field (under "mixed", a cached count 20 w short passes reading "ii" and
        #   counts 19 w short). P holding the reads and the writes, OpenRouter's convention, or a right cached
        #   count rules it out;
        # - P under even its own convention's count: tokens in no field, which "iv" takes for writes at
        #   CACHE_WRITE_SHARE times the input price, so it can count up to a fifth of them short.
        # The spec's reading "iii" would add a third, a write count under the truth while P leaves out the writes
        # only; measured_input leaves it out (test_an_off_list_read_price_or_a_short_write_count_gives_no_count).
        cases = counted_cases = 0
        low = []
        # Cached and written counts of 1 to 3 sit where half an input price is the tolerance (T7).
        grid = [(u, c, w, completion) for u in (0, 7, 5_000) for c in (0, 1, 2, 3, 10, 1_000, 40_000)
                for w in (0, 1, 2, 3, 50, 950, 5_000) for completion in (0, 1_000)]
        for uncached, cached, written, completion in grid:
            true = uncached + cached + written
            cost = list_cost(uncached, cached, written, completion)
            for convention in CONVENTIONS:
                exact = {"P": reported_prompt(convention, uncached, cached, written), "c": cached, "w": written,
                         "C": completion}
                for fields in reported_fields(exact):
                    response = openrouter_response(fields["P"] or 0, fields["c"], fields["w"], fields["C"] or 0, cost)
                    if fields["P"] is None:
                        response.usage.prompt_tokens = None
                    if fields["C"] is None:
                        response.usage.completion_tokens = None
                    counted, reply, reading = read(response)
                    cases += 1
                    counted_cases += counted is not None
                    if fields["P"] is None or fields["C"] is None:
                        self.assertIsNone(counted)
                    # P 0 is no count (M4): under "exclusive" with nothing uncached, P is 0.
                    if fields == exact and written > 0 and exact["P"] > 0 and convention in ("inclusive",
                                                                                         "exclusive"):
                        self.assertEqual((counted, reading), (true, "i" if convention == "inclusive" else "ii"))
                    p_short = fields["P"] is not None and fields["P"] < exact["P"]
                    c_short = (fields["c"] or 0) < cached
                    stated = p_short or (c_short and convention != "inclusive")
                    if counted is not None and counted < true and not stated:
                        low.append((convention, fields, true, counted, reading))
                self.assertIsNone(read(openrouter_response(exact["P"], cached, written, completion, None))[0])
        # (m) 5,497 of the 18,822 cases give a count: a P of 0 gives none (M4), as under "exclusive" with nothing
        # uncached.
        self.assertGreater(cases, 18_000)
        self.assertGreater(counted_cases, 5_400)
        self.assertEqual(low, [])


if __name__ == "__main__":
    unittest.main()
