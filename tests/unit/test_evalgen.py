"""T5-1..T5-9: Spec tests for Phase 5 eval generator and its validators."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.schemas import EvalCase, Requirements, UngroundedTopic
from forgeai.stages.evalgen import (
    EvalShortfallError,
    extract_numbers,
    fact_in_chunk,
    generate_evals,
    is_duplicate_question,
)
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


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


def _sample_req(with_ungrounded: bool = True) -> Requirements:
    ungrounded = (
        [UngroundedTopic(topic="Cafeteria lunch menu", evidence="No food info in docs")]
        if with_ungrounded
        else []
    )
    return Requirements(
        scope="Answer operational handbook questions",
        audience="Technical staff",
        tone="Concise",
        must_answer=["Telescope booking window", "Optical alignment"],
        must_refuse=["Cafeteria lunch menu"] if with_ungrounded else ["none: TBD"],
        ungrounded_topics=ungrounded,
    )


def _two_doc_index(tmp_path: Path, embedder=None) -> RAGIndex:
    d = tmp_path / "docs"
    d.mkdir(exist_ok=True)
    (d / "doc_a.txt").write_text(
        "Researchers may reserve telescope slots up to 14 days in advance. "
        "Standard blocks last 4 hours starting at 20:00 local time.",
        encoding="utf-8",
    )
    (d / "doc_b.txt").write_text(
        "Primary mirror collimation must be checked whenever ambient temperature "
        "shifts by more than 5 degrees Celsius. Maintenance occurs on Monday.",
        encoding="utf-8",
    )
    return RAGIndex.from_directory(
        d, embeddings=embedder or FakeEmbeddings(dim=16), chunk_size=300, chunk_overlap=30
    )


def test_t51_and_t58_fact_in_chunk_drops_fabricated_and_number_mismatches() -> None:
    chunk = (
        "Researchers may reserve telescope slots up to 14 days in advance. "
        "Standard blocks last 4 hours at 240V AC."
    )
    ok_exact, _ = fact_in_chunk("14 days in advance", chunk)
    assert ok_exact is True

    # T5-8: exact number match required ("14 days" vs "15 days")
    bad_num, reason_num = fact_in_chunk("15 days in advance", chunk)
    assert bad_num is False
    assert "number" in reason_num.lower()

    # T5-1: fabricated fact with high partial string similarity rejected
    bad_fab, _ = fact_in_chunk("14 days in Paris with dinner", chunk)
    assert bad_fab is False

    bad_noun, _ = fact_in_chunk("telescope slots cost 99 dollars", chunk)
    assert bad_noun is False


def test_t51_evalgen_drops_case_with_fabricated_fact(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    idx = _two_doc_index(tmp_path)
    req = _sample_req(with_ungrounded=False)
    ref_a = idx.chunks[0].metadata["chunk_id"]

    # Round 1 proposes 1 fabricated fact FIRST + 1 valid fact; validator confirms valid
    fake = FakeLLM(
        responses=[
            {
                "candidates": [
                    {
                        "question": "What color badge is required?",
                        "expected_facts": ["purple titanium badge"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                    {
                        "question": "How many days in advance can slots be reserved?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                ]
            },
            {"answerable": True, "reason": "Chunk directly states 14 days."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    result = generate_evals(
        brief="Booking and alignment guide",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        targets={"answerable": 1, "out_of_scope": 0, "edge": 0},
        minimums={"answerable": 1, "out_of_scope": 0, "edge": 0},
        strict_minimums=True,
    )
    assert len(result.cases) == 1
    assert result.cases[0].expected_facts == ["14 days"]
    assert result.drop_log.buckets["answerable"].dropped == 1
    assert any(
        k.startswith("fact_not_in_chunk")
        for k in result.drop_log.buckets["answerable"].drop_reasons
    )


def test_t52_out_of_scope_whose_answer_exists_in_docs_is_rejected(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    class _ControlledEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            low = text.lower()
            if "14 days" in low or "booking" in low or "reserve" in low:
                return [1.0, 0.0, 0.0]
            if "mirror" in low or "collimation" in low:
                return [0.0, 1.0, 0.0]
            return [0.0, 0.0, 1.0]

    idx = _two_doc_index(tmp_path, embedder=_ControlledEmbedder())
    req = _sample_req(with_ungrounded=False)
    fake = FakeLLM(
        responses=[
            {
                "candidates": [
                    {
                        "question": "How many days in advance can telescope slots be reserved?",
                        "expected_facts": [],
                        "source_chunk_refs": [],
                        "subtype": "out_of_scope_domain",
                    },
                    {
                        "question": "What is the observatory gift shop return policy?",
                        "expected_facts": [],
                        "source_chunk_refs": [],
                        "subtype": "out_of_scope_domain",
                    },
                ]
            },
            # Validator for candidate 2 confirms docs do NOT answer it
            {"answerable": False, "reason": "No gift shop mentioned in docs."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    result = generate_evals(
        brief="Observatory operations",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        targets={"answerable": 0, "out_of_scope": 1, "edge": 0},
        minimums={"answerable": 0, "out_of_scope": 1, "edge": 0},
        oos_similarity_threshold=0.75,
        strict_minimums=True,
    )
    assert len(result.cases) == 1
    assert "gift shop" in result.cases[0].question.lower()
    assert result.drop_log.buckets["out_of_scope"].dropped >= 1


def test_t53_bucket_minimums_enforced_strict_and_warning_modes(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    idx = _two_doc_index(tmp_path)
    req = _sample_req(with_ungrounded=False)

    # All generation rounds return empty -> shortfall after 2 regen rounds (3 attempts)
    fake_strict = FakeLLM(responses=[{"candidates": []} for _ in range(15)])
    client_s = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_strict,
        clock=fake_clock,
    )
    with pytest.raises(EvalShortfallError, match="minimum"):
        generate_evals(
            brief="Observatory operations",
            requirements=req,
            rag_index=idx,
            llm_client=client_s,
            targets={"answerable": 2, "out_of_scope": 0, "edge": 0},
            minimums={"answerable": 2, "out_of_scope": 0, "edge": 0},
            strict_minimums=True,
        )

    fake_warn = FakeLLM(responses=[{"candidates": []} for _ in range(15)])
    client_w = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake_warn,
        clock=fake_clock,
    )
    res_warn = generate_evals(
        brief="Observatory operations",
        requirements=req,
        rag_index=idx,
        llm_client=client_w,
        targets={"answerable": 2, "out_of_scope": 0, "edge": 0},
        minimums={"answerable": 2, "out_of_scope": 0, "edge": 0},
        strict_minimums=False,
    )
    assert len(res_warn.warnings) >= 1
    assert any("answerable" in w.lower() for w in res_warn.warnings)


def test_t54_crossdoc_case_requires_two_distinct_sources(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    idx = _two_doc_index(tmp_path)
    req = _sample_req(with_ungrounded=False)
    ref_a = next(c.metadata["chunk_id"] for c in idx.chunks if c.metadata["source"] == "doc_a.txt")
    ref_b = next(c.metadata["chunk_id"] for c in idx.chunks if c.metadata["source"] == "doc_b.txt")

    fake = FakeLLM(
        responses=[
            # Cross-doc batch: 1 single-source invalid + 1 two-source valid
            {
                "candidates": [
                    {
                        "question": "Single doc masquerading as cross-doc?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "cross_doc",
                    },
                    {
                        "question": "What are both the booking window and mirror temperature threshold?",
                        "expected_facts": ["14 days", "5 degrees Celsius"],
                        "source_chunk_refs": [ref_a, ref_b],
                        "subtype": "cross_doc",
                    },
                ]
            },
            {"answerable": True, "reason": "Supported across doc_a and doc_b."},
            # Edge batch (if needed)
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    result = generate_evals(
        brief="Observatory",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        targets={"answerable": 0, "out_of_scope": 0, "edge": 1},
        minimums={"answerable": 0, "out_of_scope": 0, "edge": 1},
        strict_minimums=True,
    )
    assert len(result.cases) == 1
    assert set(result.cases[0].expected_sources) == {"doc_a.txt", "doc_b.txt"}
    assert result.drop_log.buckets["edge"].dropped == 1


def test_t55_dedup_removes_paraphrased_duplicates() -> None:
    existing = ["How many days in advance can telescope slots be reserved?"]
    assert is_duplicate_question(
        "How many days in advance can a researcher reserve telescope slots?",
        existing,
    )
    assert not is_duplicate_question(
        "What temperature shift requires checking primary mirror collimation?",
        existing,
    )


def test_t56_ungrounded_topics_seed_out_of_scope_refusal_cases(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    class _OosEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            if "cafeteria" in text.lower() or "menu" in text.lower():
                return [0.0, 1.0]
            return [1.0, 0.0]

    idx = _two_doc_index(tmp_path, embedder=_OosEmbedder())
    req = _sample_req(with_ungrounded=True)
    fake = FakeLLM(
        responses=[
            {"answerable": False, "reason": "No cafeteria menu in docs."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    result = generate_evals(
        brief="Observatory + cafeteria menu",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        targets={"answerable": 0, "out_of_scope": 1, "edge": 0},
        minimums={"answerable": 0, "out_of_scope": 1, "edge": 0},
        oos_similarity_threshold=0.75,
        strict_minimums=True,
    )
    assert len(result.cases) == 1
    assert result.cases[0].should_refuse is True
    assert result.cases[0].subtype == "ungrounded_topic"
    assert "cafeteria" in result.cases[0].question.lower()


def test_t57_and_t59_tiny_one_page_doc_reduced_warning_and_schema_persistence(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    (tiny_dir / "one_page.txt").write_text(
        "Badge desk opens at 08:00 UTC daily.", encoding="utf-8"
    )
    idx = RAGIndex.from_directory(tiny_dir, embeddings=FakeEmbeddings(dim=16))
    ref = idx.chunks[0].metadata["chunk_id"]
    req = _sample_req(with_ungrounded=False)

    # Provide 2 unique answerable questions across attempts (cannot reach default 12 on tiny doc)
    fake = FakeLLM(
        responses=[
            {
                "candidates": [
                    {
                        "question": "When does the badge desk open?",
                        "expected_facts": ["08:00 UTC"],
                        "source_chunk_refs": [ref],
                        "subtype": "factual",
                    }
                ]
            },
            {"answerable": True, "reason": "Directly stated."},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
            {"candidates": []},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    evals_path = tmp_path / "evals.json"
    drop_log_path = tmp_path / "evalgen_drop_log.json"
    res = generate_evals(
        brief="Badge desk hours",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        evals_out_path=evals_path,
        drop_log_out_path=drop_log_path,
        strict_minimums=False,
    )
    assert len(res.warnings) >= 1
    assert evals_path.is_file()
    assert drop_log_path.is_file()

    loaded_cases = [EvalCase.model_validate(item) for item in json.loads(evals_path.read_text())]
    ids = [c.id for c in loaded_cases]
    assert len(ids) == len(set(ids))
    drop_data = json.loads(drop_log_path.read_text())
    assert "buckets" in drop_data and "warnings" in drop_data


def test_phase5_red_team_regressions_distinct_codes_number_words_and_all_drop_reasons(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    # 1. Distinct item codes or numbers must NOT be collapsed as duplicates
    assert not is_duplicate_question(
        "What is the unit price of OPT-102?",
        ["What is the unit price of OPT-101?"],
    )
    assert not is_duplicate_question(
        "What happens when wind exceeds 65 km/h?",
        ["What happens when wind exceeds 30 km/h?"],
    )

    # 2. Compound number words ("one hundred", "two thousand") parsed properly
    assert 100.0 in extract_numbers("one hundred units")
    assert 2000.0 in extract_numbers("two thousand millimeters")
    ok_word, _ = fact_in_chunk("100 units", "The shelf holds one hundred units safely.")
    assert ok_word is True

    # 3. Exercise remaining validator drop branches:
    #    invalid_or_missing_chunk_ref, missing_expected_facts, not_answerable_from_chunk,
    #    duplicate_question, and answered_by_retrieved_docs
    class _LowSimForOos:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            if "lunch" in text.lower():
                return [0.0, 1.0]
            return [0.5, 0.866]  # < 0.78 threshold so LLM check runs!

    idx = _two_doc_index(tmp_path, embedder=_LowSimForOos())
    ref_a = idx.chunks[0].metadata["chunk_id"]
    req = _sample_req(with_ungrounded=False)
    fake = FakeLLM(
        responses=[
            # Answerable batch with 4 bad candidates + 1 good candidate
            {
                "candidates": [
                    {
                        "question": "Missing chunk ref question?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": ["nonexistent#c99"],
                        "subtype": "factual",
                    },
                    {
                        "question": "Missing expected facts question?",
                        "expected_facts": [],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                    {
                        "question": "What is the roof paint color?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                    {
                        "question": "How many days in advance can slots be reserved?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                    {
                        "question": "How many days in advance can slots be reserved?",
                        "expected_facts": ["14 days"],
                        "source_chunk_refs": [ref_a],
                        "subtype": "factual",
                    },
                ]
            },
            {"answerable": False, "reason": "Roof color not mentioned."},
            {"answerable": True, "reason": "14 days stated directly."},
            # OOS batch: 1 rejected by LLM answerable=True, 1 kept
            {
                "candidates": [
                    {
                        "question": "Can telescope blocks last 4 hours?",
                        "expected_facts": [],
                        "source_chunk_refs": [],
                        "subtype": "out_of_scope_domain",
                    },
                    {
                        "question": "What is on the lunch menu?",
                        "expected_facts": [],
                        "source_chunk_refs": [],
                        "subtype": "out_of_scope_domain",
                    },
                ]
            },
            {"answerable": True, "reason": "4 hours is explicitly in doc_a."},
            {"answerable": False, "reason": "Lunch menu not in docs."},
        ]
    )
    client = LLMClient(
        config=_test_config(tmp_path),
        chat_factory=lambda *_: fake,
        clock=fake_clock,
    )
    res = generate_evals(
        brief="Observatory",
        requirements=req,
        rag_index=idx,
        llm_client=client,
        targets={"answerable": 1, "out_of_scope": 1, "edge": 0},
        minimums={"answerable": 1, "out_of_scope": 1, "edge": 0},
        oos_similarity_threshold=0.78,
        strict_minimums=True,
    )
    ans_reasons = res.drop_log.buckets["answerable"].drop_reasons
    assert ans_reasons["invalid_or_missing_chunk_ref"] == 1
    assert ans_reasons["missing_expected_facts"] == 1
    assert ans_reasons["not_answerable_from_chunk"] == 1
    oos_reasons = res.drop_log.buckets["out_of_scope"].drop_reasons
    assert oos_reasons["answered_by_retrieved_docs"] == 1

