"""
A run of main.main() as GitHub Actions would start it, in a process of its
own, with the offline fakes from support.py: SYNTHETIC questions, model
answers, keys and costs, and no network. tests/test_run_log.py reads what
this process writes to stdout and stderr, which is what the run's log on
GitHub would show.

    python tests/live_run_driver.py <scenario> <folder> [main.py arguments ...]

Scenarios:
- batch: every question is forecast, and each model call also writes its
  prompt everywhere it could (print, stderr, the file descriptors,
  sys.__stdout__, a warning and litellm's logger), as a chatty library might;
- failure: the forecast of one question fails with model output in the
  exception's message;
- listing: the list of questions cannot be fetched, with question text in the
  exception's message (the run carries on and ends on an alert);
- crash: choosing the questions raises, with question text in the exception's
  message, which ends the run;
- local: like batch, but not on GitHub Actions;
- parity: parity is on (GLASS_EARTH_PARITY) for three yes/no questions, one
  at a time. Every draw and every single forecast gives a made-up value of
  its own (PARITY_DRAW_PERCENTS, PARITY_SINGLE_PERCENT), one draw's call
  fails and one draw ends at its token limit, so some questions get fewer
  than five draws. tests/test_parity_rulings_dec21.py reads its console.
"""

from __future__ import annotations

import copy
import logging
import os
import sys
import warnings
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import support  # noqa: E402  (blocks the network and keeps real keys out first)

MARKER = "SYNTHETIC-CONTENT-MARKER"
OPTIONS = ["SYNTHETIC Amberflow", "SYNTHETIC Brightwater", "SYNTHETIC Coldbrook"]
# The parity scenario: what each draw answers, by its number among the draw
# calls of the run, and what every single forecast answers. Percent.
PARITY_DRAW_PERCENTS = (
    13.57, 24.68, 35.79, 46.81, 57.93, 12.34, 23.45, 34.56, 45.67, 56.78,
    17.29, 28.31, 39.42, 41.53, 52.64, 14.26, 25.37, 36.48, 47.59, 58.61,
)
PARITY_SINGLE_PERCENT = 86.42
PARITY_FAILED_DRAW = 2
PARITY_CUT_OFF_DRAW = 12


def binary_post(n: int) -> dict:
    title = f"SYNTHETIC: Will made-up event number {n} happen?"
    return {
        "id": 7000 + n,
        "title": title,
        "projects": {
            "tournament": [{"id": 77002, "slug": "fall-futureeval-2026", "name": "SYNTHETIC tournament"}],
            "default_project": {"id": 77002, "visibility": "normal"},
        },
        "question": {
            "id": 70000 + n,
            "title": title,
            "type": "binary",
            "status": "open",
            "description": "SYNTHETIC background.",
            "resolution_criteria": "SYNTHETIC: resolves Yes if the made-up event happens.",
            "fine_print": "SYNTHETIC fine print.",
            "open_time": "2026-10-07T20:00:00Z",
            "scheduled_close_time": "2099-01-01T10:00:00Z",
            "scheduled_resolve_time": "2099-01-01T20:00:00Z",
            "question_weight": 1.0,
            "my_forecasts": {"history": [], "latest": None},
        },
    }


def choice_post() -> dict:
    post = binary_post(9)
    post["title"] = post["question"]["title"] = "SYNTHETIC: Which made-up river floods first?"
    post["question"].update(type="multiple_choice", options=list(OPTIONS), group_variable="SYNTHETIC river")
    return post


def page() -> dict:
    groups = support.load_fixture("synthetic_group_posts.json")["results"]
    posts = [binary_post(n) for n in (1, 2, 3)] + [choice_post()] + groups
    return {"next": None, "previous": None, "results": posts}


def main() -> int:
    scenario, folder, *argv = sys.argv[1:]
    # As on GitHub: the checkout is the working folder, and RUNNER_TEMP is
    # outside it.
    work = Path(folder)
    (work / "checkout").mkdir()
    os.chdir(work / "checkout")
    os.environ.update(
        RUNNER_TEMP=str(work / "runner_temp"),
        GITHUB_RUN_ID="4242",
        GITHUB_STEP_SUMMARY=str(work / "step_summary.md"),
        METACULUS_TOKEN=support.FAKE_TOKEN,
        OPENROUTER_API_KEY="sk-or-synthetic-driver-key",
        GLASS_EARTH_LEDGER_KEY=support.FAKE_LEDGER_KEY_TEXT,
    )
    if scenario != "local":
        os.environ["GITHUB_ACTIONS"] = "true"
    if scenario == "failure":
        # A cap with room for every failed call of this scenario at its worst
        # case, so no model is rested as well (spend.py, FAILED_CALL_SHARE;
        # tests/test_failed_calls.py tests that).
        os.environ["GLASS_EARTH_DAILY_CAP_USD"] = "20.00"
    if scenario == "parity":
        # One question at a time, so the draws come in the questions' order,
        # and a cap with room for every question's draws. The questions are
        # high value: their per-question cap is set to 0.80, the cap they had
        # before Alex's answer 6 of 21 Dec 2026, evening, so a failed draw
        # still leaves one question short of its draws by its own cap.
        os.environ.update(
            GLASS_EARTH_PARITY="true", GLASS_EARTH_PARALLEL_QUESTIONS="1", GLASS_EARTH_DAILY_CAP_USD="20.00",
            GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD="0.80",
        )

    import requests

    import credit
    import forecasting_tools.ai_models.general_llm as general_llm

    models = support.SyntheticModels()
    metaculus = support.FakeMetaculus(page())
    answer = models.acompletion
    if scenario == "parity":
        import parity_fakes

        metaculus = support.FakeMetaculus(
            {"next": None, "previous": None, "results": [binary_post(n) for n in (1, 2, 3)]}
        )
        fakes = parity_fakes.ParityModels(models)
        fakes.draw_answers = {n: parity_fakes.yes(percent) for n, percent in enumerate(PARITY_DRAW_PERCENTS, start=1)}
        fakes.draw_answers[PARITY_FAILED_DRAW] = RuntimeError(f"{MARKER} model output")
        fakes.draw_endings = {PARITY_CUT_OFF_DRAW: {"finish_reason": "length"}}
        fakes.single_answer = parity_fakes.yes(PARITY_SINGLE_PERCENT)
        answer = fakes.acompletion

    async def acompletion(messages, **kwargs):
        prompt = support.prompt_text(messages)
        if scenario in ("batch", "local"):
            # Everything a chatty library could write, with question text in it.
            print(f"stray print: {prompt[:120]}")
            print(f"stray stderr: {prompt[:120]}", file=sys.stderr)
            os.write(1, f"stray fd 1: {prompt[:120]}\n".encode("utf-8", "replace"))
            os.write(2, f"stray fd 2: {prompt[:120]}\n".encode("utf-8", "replace"))
            sys.__stdout__.write(f"stray __stdout__: {prompt[:120]}\n")
            sys.__stdout__.flush()
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.warn(f"stray warning: {prompt[:120]}")
            logging.getLogger("LiteLLM").warning(f"stray LiteLLM warning: {prompt[:120]}")
        if scenario == "failure" and "professional forecaster" in prompt and "number 2" in prompt:
            raise RuntimeError(f"{MARKER} model output: {prompt[:300]}")
        return await answer(messages, **kwargs)

    general_llm.acompletion = acompletion
    real_get = metaculus.get

    def get(url, params=None, **kwargs):
        if scenario == "listing" and url.endswith("/posts/"):
            raise RuntimeError(f"{MARKER} while reading SYNTHETIC: Will made-up event number 1 happen?")
        return real_get(url, params, **kwargs)

    requests.get, requests.post = get, metaculus.post
    key = support.FakeOpenRouterKey()
    key.report = {"data": {"limit": Decimal("20"), "limit_remaining": Decimal("12.50"), "usage": Decimal("7.50")}}
    credit.fetch_key_info = key

    import main

    if scenario == "crash":

        def broken_selection(self, questions):
            raise RuntimeError(f"{MARKER} while selecting SYNTHETIC: Will made-up event number 1 happen?")

        main.GlassEarthBot._select_questions = broken_selection

    return main.main(copy.copy(argv))


if __name__ == "__main__":
    sys.exit(main())
