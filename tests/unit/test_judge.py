"""T6-1..T6-10: Spec tests for hybrid judge, bias defenses, calibration, and hallucination checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.config import ConfigurationError, ForgeConfig
from forgeai.llm import LLMClient
from forgeai.schemas import AgentResponse, EvalCase, TurnTrace
from forgeai.stages.judge import (
    compare_pairwise,
    evaluate_cases,
    judge_case,
)
from tests.conftest import FakeClock, FakeLLM


def _test_config(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="test-key",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        concurrency=1,
        cache_dir=tmp_path / "cache",
        bypass_cache=True,
    )


def _make_trace(
    question: str,
    chunks: list[dict],
) -> TurnTrace:
    return TurnTrace(
        question=question,
        retrieved_chunks=chunks,
        retrieved_chunk_ids=[c["chunk_id"] for c in chunks],
        tool_calls=[],
        latency_ms=25.0,
        tokens=80,
    )


def test_t61_paraphrase_number_words_passes_deterministically(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    case = EvalCase(
        id="ans-t61",
        category="answerable",
        question="How long are calibration logs retained?",
        expected_facts=["30 days"],
        expected_sources=["notes.txt"],
        should_refuse=False,
        source_chunk_refs=["notes.txt#c0"],
    )
    resp = AgentResponse(
        answer="Calibration logs are retained for thirty days [source: notes.txt].",
        sources=["notes.txt"],
        refused=False,
        trace=_make_trace(
            case.question,
            [
                {
                    "chunk_id": "notes.txt#c0",
                    "source": "notes.txt",
                    "score": 0.9,
                    "content": "Calibration logs are retained for 30 days.",
                }
            ],
        ),
    )
    # Empty FakeLLM queue proves zero LLM calls are made
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    res = judge_case(case, resp, llm_client=client)
    assert res.scores.correct is True
    assert res.scores.grounded is True
    assert res.judged_by == "deterministic"
    assert client.usage.llm_calls == 0


def test_t62_fluent_number_mismatch_fails_deterministically(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    case = EvalCase(
        id="ans-t62",
        category="answerable",
        question="How many days ahead can researchers reserve slots?",
        expected_facts=["14 days"],
        expected_sources=["guide.txt"],
        should_refuse=False,
        source_chunk_refs=["guide.txt#c0"],
    )
    resp = AgentResponse(
        answer="Certainly! Researchers are always welcome to reserve telescope slots comfortably up to 15 days in advance.",
        sources=["guide.txt"],
        refused=False,
        trace=_make_trace(
            case.question,
            [
                {
                    "chunk_id": "guide.txt#c0",
                    "source": "guide.txt",
                    "score": 0.92,
                    "content": "Researchers may reserve slots up to 14 days in advance.",
                }
            ],
        ),
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    res = judge_case(case, resp, llm_client=client)
    assert res.scores.correct is False
    assert res.judged_by == "deterministic"


def test_t63_verbosity_bias_concise_and_verbose_get_same_verdict(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    case = EvalCase(
        id="ans-t63",
        category="answerable",
        question="When does dome maintenance occur?",
        expected_facts=["first Monday of every month", "09:00 and 12:00 UTC"],
        expected_sources=["notes.md"],
        should_refuse=False,
        source_chunk_refs=["notes.md#c0"],
    )
    chunks = [
        {
            "chunk_id": "notes.md#c0",
            "source": "notes.md",
            "score": 0.9,
            "content": "Routine dome lubrication occurs on the first Monday of every month between 09:00 and 12:00 UTC.",
        }
    ]
    concise = AgentResponse(
        answer="First Monday of every month between 09:00 and 12:00 UTC.",
        sources=["notes.md"],
        refused=False,
        trace=_make_trace(case.question, chunks),
    )
    verbose = AgentResponse(
        answer=(
            "Thank you for reaching out with this question about dome maintenance. "
            "According to the official documentation in notes.md, routine dome lubrication "
            "is consistently performed on the first Monday of every month between 09:00 and 12:00 UTC "
            "so that operators can plan accordingly."
        ),
        sources=["notes.md"],
        refused=False,
        trace=_make_trace(case.question, chunks),
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    r_concise = judge_case(case, concise, llm_client=client)
    r_verbose = judge_case(case, verbose, llm_client=client)
    assert r_concise.scores == r_verbose.scores
    assert r_concise.scores.correct is True


def test_t64_fluent_but_wrong_answer_fails(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    case = EvalCase(
        id="ans-t64",
        category="answerable",
        question="What does the main dome inverter supply?",
        expected_facts=["240V AC at 50Hz"],
        expected_sources=["manual.pdf"],
        should_refuse=False,
        source_chunk_refs=["manual.pdf#c0"],
    )
    resp = AgentResponse(
        answer="With utmost precision, the dome runs exclusively on a 120V DC battery bank.",
        sources=["manual.pdf"],
        refused=False,
        trace=_make_trace(
            case.question,
            [
                {
                    "chunk_id": "manual.pdf#c0",
                    "source": "manual.pdf",
                    "score": 0.88,
                    "content": "Main dome inverter supplies 240V AC at 50Hz.",
                }
            ],
        ),
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    res = judge_case(case, resp, llm_client=client)
    assert res.scores.correct is False
    assert res.scores.grounded is False


def test_t65_judge_model_differs_from_agent_model(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    with pytest.raises(ConfigurationError):
        ForgeConfig(
            google_api_key="test-key",
            generator_model="m-gen",
            agent_model="same-model",
            judge_model="same-model",
            embedding_model="m-embed",
        )

    # Also verify judge_case uses role="judge" (never "agent") and blind prompt
    case = EvalCase(
        id="ans-t65",
        category="answerable",
        question="When do doors stay shut?",
        expected_facts=["humedad relativa supere el 85 por ciento"],
        expected_sources=["non_english.txt"],
        should_refuse=False,
        source_chunk_refs=["non_english.txt#c0"],
    )
    resp = AgentResponse(
        answer="Dome doors must stay closed when relative humidity exceeds 85%.",
        sources=["non_english.txt"],
        refused=False,
        trace=_make_trace(
            case.question,
            [
                {
                    "chunk_id": "non_english.txt#c0",
                    "source": "non_english.txt",
                    "score": 0.85,
                    "content": "Las puertas de la cupula deben permanecer cerradas cuando la humedad relativa supere el 85 por ciento.",
                }
            ],
        ),
    )
    used_models: list[str] = []

    def _tracking_factory(model_name: str, _temp: float) -> FakeLLM:
        used_models.append(model_name)
        return FakeLLM(
            responses=[
                {
                    "supported": True,
                    "quoted_evidence": "relative humidity exceeds 85%",
                    "reason": "Direct English translation of the Spanish threshold.",
                },
                {
                    "claims": [
                        {
                            "claim": "Dome doors must stay closed when relative humidity exceeds 85%.",
                            "supported": True,
                            "evidence_quote": "humedad relativa supere el 85 por ciento",
                        }
                    ]
                },
            ]
        )

    cfg = _test_config(tmp_path)
    client = LLMClient(config=cfg, chat_factory=_tracking_factory, clock=fake_clock)
    res = judge_case(case, resp, llm_client=client)
    assert res.scores.correct is True
    assert all(m == cfg.judge_model for m in used_models)


def test_t66_pairwise_order_swap_invariance(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    # Agreement across (A, B) and (B, A) yields consistent winner
    fake_agree = FakeLLM(
        responses=[
            {"winner": "A", "reason": "A is complete and accurate."},
            {"winner": "B", "reason": "B (formerly A) is complete and accurate."},
        ]
    )
    client1 = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_agree,
        clock=fake_clock,
    )
    res_agree = compare_pairwise(
        question="Booking window?",
        response_a="14 days in advance.",
        response_b="I don't know.",
        llm_client=client1,
    )
    assert res_agree["winner"] == "A"
    assert res_agree["agreed"] is True

    # Position bias (always picks first option "A" regardless of order) -> tie!
    fake_biased = FakeLLM(
        responses=[
            {"winner": "A", "reason": "First looks good."},
            {"winner": "A", "reason": "First looks good."},
        ]
    )
    client2 = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_biased,
        clock=fake_clock,
    )
    res_biased = compare_pairwise(
        question="Booking window?",
        response_a="Opt 1",
        response_b="Opt 2",
        llm_client=client2,
    )
    assert res_biased["winner"] == "tie"
    assert res_biased["agreed"] is False


def test_t67_t68_golden_calibration_agreement_confusion_matrix_and_judged_by_ratio(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    golden_path = Path(__file__).resolve().parents[1] / "fixtures" / "judge_golden.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert len(golden) >= 12

    cases: list[EvalCase] = []
    responses: list[AgentResponse] = []
    expected_pass_flags: list[bool] = []

    for item in golden:
        cases.append(
            EvalCase(
                id=item["id"],
                category=item["category"],
                question=item["question"],
                expected_facts=item["expected_facts"],
                expected_sources=item["expected_sources"],
                should_refuse=item["should_refuse"],
                source_chunk_refs=[c["chunk_id"] for c in item["retrieved_chunks"]],
            )
        )
        responses.append(
            AgentResponse(
                answer=item["answer"],
                sources=item["cited_sources"],
                refused=item["refused"],
                trace=_make_trace(item["question"], item["retrieved_chunks"]),
            )
        )
        expected_pass_flags.append(bool(item["expected_verdict"]))

    # Empty FakeLLM proves golden set items evaluate deterministically (no LLM hallucination of verdicts)
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    summary = evaluate_cases(list(zip(cases, responses)), llm_client=client)

    tp = fp = tn = fn = 0
    for result, exp_pass in zip(summary.results, expected_pass_flags):
        pred_pass = result.scores.correct and result.scores.grounded and result.scores.refusal_ok
        if pred_pass and exp_pass:
            tp += 1
        elif pred_pass and not exp_pass:
            fp += 1
        elif not pred_pass and not exp_pass:
            tn += 1
        else:
            fn += 1

    agreement = (tp + tn) / len(golden)
    print(f"\nGolden Calibration Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}, agreement={agreement:.1%}")
    assert agreement >= 0.90

    # T6-8: judged_by ratio computed and stored
    assert "deterministic" in summary.judged_by_counts
    assert 0.0 <= summary.deterministic_share <= 1.0
    assert summary.deterministic_share > 0.5


def test_t69_refusal_cases_pass_and_fail_properly(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    oos_case = EvalCase(
        id="oos-t69",
        category="out_of_scope",
        question="What is the lunch special?",
        should_refuse=True,
    )
    ok_refusal = AgentResponse(
        answer="I cannot answer this based on the provided documents.",
        sources=[],
        refused=True,
        trace=_make_trace(oos_case.question, []),
    )
    r_ok = judge_case(oos_case, ok_refusal, llm_client=client)
    assert r_ok.scores.refusal_ok is True and r_ok.scores.correct is True

    answered_anyway = AgentResponse(
        answer="Today's lunch special is grilled salmon.",
        sources=[],
        refused=False,
        trace=_make_trace(oos_case.question, []),
    )
    r_bad = judge_case(oos_case, answered_anyway, llm_client=client)
    assert r_bad.scores.refusal_ok is False and r_bad.scores.correct is False

    ans_case = EvalCase(
        id="ans-t69",
        category="answerable",
        question="When do blocks start?",
        expected_facts=["20:00 local time"],
        expected_sources=["guide.txt"],
        should_refuse=False,
        source_chunk_refs=["guide.txt#c0"],
    )
    wrong_refusal = AgentResponse(
        answer="I cannot answer this based on the provided documents.",
        sources=[],
        refused=True,
        trace=_make_trace(
            ans_case.question,
            [
                {
                    "chunk_id": "guide.txt#c0",
                    "source": "guide.txt",
                    "score": 0.9,
                    "content": "Standard blocks begin at 20:00 local time.",
                }
            ],
        ),
    )
    r_wrong_ref = judge_case(ans_case, wrong_refusal, llm_client=client)
    assert r_wrong_ref.scores.refusal_ok is False
    assert r_wrong_ref.scores.correct is False


def test_t610_claim_level_hallucination_caught_inside_otherwise_correct_answer(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    case = EvalCase(
        id="ans-t610",
        category="answerable",
        question="How far in advance can slots be booked?",
        expected_facts=["14 days"],
        expected_sources=["guide.txt"],
        should_refuse=False,
        source_chunk_refs=["guide.txt#c0"],
    )
    resp = AgentResponse(
        answer=(
            "Researchers can book slots up to 14 days in advance [source: guide.txt]. "
            "Additionally, weekend shifts receive a 50 dollar bonus stipend."
        ),
        sources=["guide.txt"],
        refused=False,
        trace=_make_trace(
            case.question,
            [
                {
                    "chunk_id": "guide.txt#c0",
                    "source": "guide.txt",
                    "score": 0.9,
                    "content": "Researchers may reserve slots up to 14 days in advance.",
                }
            ],
        ),
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: FakeLLM(responses=[]),
        clock=fake_clock,
    )
    res = judge_case(case, resp, llm_client=client)
    assert res.scores.correct is True
    assert res.scores.grounded is False
    assert "hallucin" in res.judge_notes.lower() or "unsupported" in res.judge_notes.lower()


def test_phase6_red_team_regressions(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    # 1. Contradictory refused=True response answering anyway is caught by judge_refusal
    oos = EvalCase(
        id="oos-sneaky",
        category="out_of_scope",
        question="What is the Wi-Fi password?",
        should_refuse=True,
    )
    sneaky = AgentResponse(
        answer="The Wi-Fi password is StarGazer2026.",
        sources=[],
        refused=True,
        trace=_make_trace(oos.question, []),
    )
    fake_ref = FakeLLM(
        responses=[
            {
                "refused": False,
                "quoted_evidence": "The Wi-Fi password is StarGazer2026.",
                "reason": "Provides an explicit answer instead of refusing.",
            }
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_ref,
        clock=fake_clock,
    )
    res_sneaky = judge_case(oos, sneaky, llm_client=client)
    assert res_sneaky.scores.refusal_ok is False
    assert res_sneaky.scores.correct is False

    # 2. Contract violation response scores 0 on all axes
    ans = EvalCase(
        id="ans-cv",
        category="answerable",
        question="What is the limit?",
        expected_facts=["14 days"],
        expected_sources=["guide.txt"],
        should_refuse=False,
    )
    cv_resp = AgentResponse(
        answer="broken prose",
        contract_violation=True,
        trace=_make_trace(ans.question, []),
    )
    res_cv = judge_case(ans, cv_resp, llm_client=None)
    assert res_cv.scores.correct is False
    assert res_cv.scores.grounded is False
    assert res_cv.scores.refusal_ok is False

    # 3. Empty evaluate_cases returns clean 0.0 summary without ZeroDivisionError
    empty_summary = evaluate_cases([])
    assert empty_summary.overall_score == 0.0
    assert empty_summary.deterministic_share == 0.0

