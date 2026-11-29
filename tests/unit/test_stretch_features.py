"""Phase 12 spec and regression tests for pairwise comparator, bundle exporter, and runner chat."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from forgeai.compare import AgentComparisonReport, compare_agents, compare_run_versions
from forgeai.config import ForgeConfig
from forgeai.export import export_agent_bundle
from forgeai.forge import main as forge_main
from forgeai.llm import LLMClient
from forgeai.rag import RAGIndex
from forgeai.runner import interactive_chat, main as runner_main
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    OutputContract,
    Provenance,
    RetrievalConfig,
)
from tests.conftest import FakeClock, FakeEmbeddings, FakeLLM


def _test_config(tmp_path: Path) -> ForgeConfig:
    return ForgeConfig(
        google_api_key="AIza" + "FakeStretchKey1234567890",
        generator_model="fake-gen",
        agent_model="fake-agent",
        judge_model="fake-judge",
        embedding_model="fake-embed",
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        bypass_cache=True,
    )


def _sample_agents() -> tuple[AgentDefinition, AgentDefinition]:
    base_contract = OutputContract(
        refusal_format="I cannot answer this based on the provided documents.",
        citation_format="[source: <filename>]",
    )
    a0 = AgentDefinition(
        name="obs-assistant",
        version="v0",
        system_prompt="## Role and Scope\nAnswer basic questions.\n## Grounding and Citations\nUse context.\n## Refusal Policy\nRefuse.",
        retrieval=RetrievalConfig(chunk_size=300, chunk_overlap=40, top_k=3, score_threshold=0.3),
        tools=[],
        output_contract=base_contract,
        provenance=Provenance(requirements_hash="h0", changed_by_iteration=0),
    )
    a1 = a0.model_copy(
        update={
            "version": "v1",
            "system_prompt": a0.system_prompt + "\nInclude exact units and citations.",
            "provenance": Provenance(requirements_hash="h0", changed_by_iteration=1, notes=["improved units"]),
        }
    )
    return a0, a1


def test_p12_01_blind_pairwise_comparator_handles_swap_and_agreement(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Slots reserve up to 14 days ahead.", encoding="utf-8")
    a0, a1 = _sample_agents()
    evals = [
        EvalCase(
            id="ans-001",
            category="answerable",
            subtype="factual",
            question="How far ahead can slots be reserved?",
            expected_facts=["14 days"],
            expected_sources=["guide.txt"],
            should_refuse=False,
        ),
        EvalCase(
            id="oos-001",
            category="out_of_scope",
            subtype="oos",
            question="What is the lunch menu?",
            expected_facts=[],
            expected_sources=[],
            should_refuse=True,
        ),
    ]
    # Note compare_agents randomizes presentation order; when B clearly wins on case 1
    # regardless of order, we use dynamic callback inspecting response lengths/contents.
    def _judge_selector(messages, _schema):
        txt = str(messages[-1].content)
        # Response A vs Response B sections inside judge_pairwise prompt
        part_a = txt.split("Response A:")[1].split("Response B:")[0]
        part_b = txt.split("Response B:")[1]
        if "14 days" in part_a and "14 days" in part_b:
            a_has_cite = "[source:" in part_a
            b_has_cite = "[source:" in part_b
            if a_has_cite and not b_has_cite:
                return {"winner": "A", "reason": "A cited source accurately."}
            if b_has_cite and not a_has_cite:
                return {"winner": "B", "reason": "B cited source accurately."}
            return {"winner": "tie", "reason": "Equivalent."}
        # Disagreement test on case 2: always pick A regardless of swap -> order bias -> collapses to tie!
        return {"winner": "A", "reason": "Order preference."}

    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=[_judge_selector] * 4)
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: FakeEmbeddings(dim=16),
        clock=fake_clock,
    )
    out_dir = tmp_path / "cmp_out"
    rep = compare_agents(
        agent_a=a0,
        agent_b=a1,
        evals=evals,
        docs_dir=docs,
        llm_client=client,
        config=cfg,
        responses_a={
            "ans-001": "Slots reserve up to 14 days ahead.",
            "oos-001": "I cannot answer this based on the provided documents.",
        },
        responses_b={
            "ans-001": "Slots reserve up to 14 days ahead [source: guide.txt].",
            "oos-001": "I cannot answer this based on the provided documents.",
        },
        out_dir=out_dir,
    )
    assert isinstance(rep, AgentComparisonReport)
    assert rep.total_compared == 2
    assert rep.b_wins == 1
    assert rep.ties == 1
    assert rep.a_wins == 0
    assert (out_dir / "comparison.md").is_file()
    assert (out_dir / "comparison.json").is_file()
    assert rep.cases[0].agreed_under_swap is True
    assert rep.cases[1].agreed_under_swap is False


def test_p12_02_compare_run_versions_via_cli_zero_redundant_inference(
    tmp_path: Path, fake_clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Slots reserve up to 14 days ahead.", encoding="utf-8")
    run_dir = tmp_path / "runs" / "demo_cmp"
    run_dir.mkdir(parents=True)
    a0, a1 = _sample_agents()
    (run_dir / "agent_v0.yaml").write_text(a0.to_yaml(), encoding="utf-8")
    (run_dir / "agent_final.yaml").write_text(a1.to_yaml(), encoding="utf-8")
    (run_dir / "checkpoint.json").write_text(
        json.dumps({"docs_dir": str(docs), "completed_nodes": ["report"]}), encoding="utf-8"
    )
    (run_dir / "evals.json").write_text(
        json.dumps(
            [
                EvalCase(
                    id="ans-001",
                    category="answerable",
                    subtype="factual",
                    question="How far ahead can slots be reserved?",
                    expected_facts=["14 days"],
                    expected_sources=["guide.txt"],
                    should_refuse=False,
                ).model_dump(mode="json")
            ]
        ),
        encoding="utf-8",
    )
    (run_dir / "responses_iter_0.json").write_text(
        json.dumps([{"iteration": 0, "case_id": "ans-001", "response": {"answer": "14 days", "sources": [], "refused": False}}]),
        encoding="utf-8",
    )
    (run_dir / "responses_iter_1.json").write_text(
        json.dumps([{"iteration": 1, "case_id": "ans-001", "response": {"answer": "Up to 14 days [source: guide.txt].", "sources": ["guide.txt"], "refused": False}}]),
        encoding="utf-8",
    )

    def _always_cite(messages, _schema):
        txt = str(messages[-1].content)
        part_a = txt.split("Response A:")[1].split("Response B:")[0]
        return {"winner": "A" if "[source:" in part_a else "B", "reason": "Better citation."}

    cfg = _test_config(tmp_path)
    fake = FakeLLM(responses=[_always_cite, _always_cite])
    client = LLMClient(config=cfg, chat_factory=lambda *_: fake, clock=fake_clock)
    rep = compare_run_versions(run_dir=run_dir, llm_client=client, config=cfg)
    assert rep.b_wins == 1
    assert rep.a_wins == 0
    assert (run_dir / "comparison.md").is_file()
    # Only 2 pairwise calls total (v0/v1 responses reused directly from disk!)
    assert client.usage.llm_calls == 2


def test_p12_03_export_agent_bundle_creates_runnable_package_and_no_secrets(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Slots reserve up to 14 days ahead.", encoding="utf-8")
    a0, a1 = _sample_agents()
    run_dir = tmp_path / "runs" / "demo_exp"
    run_dir.mkdir(parents=True)
    (run_dir / "agent_final.yaml").write_text(a1.to_yaml(), encoding="utf-8")
    (run_dir / "checkpoint.json").write_text(
        json.dumps({"docs_dir": str(docs), "completed_nodes": ["report"]}), encoding="utf-8"
    )
    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "run_id": "demo_exp",
                "final_score": 1.0,
                "stop_reason": "Zero failures remaining.",
                "config": {"google_api_key": "***"},
                "usage": {"llm_calls": 10, "total_tokens": 500},
            }
        ),
        encoding="utf-8",
    )
    idx = RAGIndex.from_directory(docs, embeddings=FakeEmbeddings(dim=16))
    idx.save(run_dir / "faiss_index")

    out_bundle = tmp_path / "exported_agent"
    cfg = _test_config(tmp_path)
    # Test CLI --export works cleanly
    bundle = export_agent_bundle(run_dir=run_dir, out_dir=out_bundle)
    assert bundle.agent_path.is_file()
    assert bundle.card_path.is_file()
    assert bundle.cli_script_path.is_file()
    assert (out_bundle / "faiss_index" / "index.faiss").is_file()
    assert (out_bundle / "faiss_index" / "chunks.json").is_file()
    assert (out_bundle / "faiss_index" / "meta.json").is_file()
    assert (out_bundle / "docs" / "guide.txt").is_file()
    card_txt = bundle.card_path.read_text(encoding="utf-8")
    assert "obs-assistant" in card_txt
    assert "AIza" not in card_txt

    # Verify exported ask.py --help executes cleanly
    proc = subprocess.run(
        [sys.executable, str(bundle.cli_script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--question" in proc.stdout

    # CLI flag smoke
    rc_cli = forge_main(
        ["--export", str(tmp_path / "cli_bundle"), "--run-dir", str(run_dir)]
    )
    assert rc_cli == 0
    assert (tmp_path / "cli_bundle" / "AGENT_CARD.md").is_file()


def test_p12_04_interactive_chat_and_index_dir_fix_in_runner(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Slots reserve up to 14 days ahead.", encoding="utf-8")
    _, agent = _sample_agents()
    cfg = _test_config(tmp_path)
    idx_dir = tmp_path / "saved_idx"
    idx = RAGIndex.from_directory(docs, embeddings=FakeEmbeddings(dim=16))
    idx.save(idx_dir)

    fake = FakeLLM(
        responses=[
            json.dumps({"answer": "Up to 14 days ahead.", "sources": ["guide.txt"], "refused": False}),
            json.dumps({"answer": "I cannot answer this based on the provided documents.", "sources": [], "refused": True}),
        ]
    )
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: FakeEmbeddings(dim=16),
        clock=fake_clock,
    )
    prompts_iter = iter(["How far ahead?", "What is lunch?", "exit"])
    outputs: list[str] = []
    history = interactive_chat(
        agent,
        docs_dir=docs,
        rag_index=RAGIndex.load(idx_dir, embeddings=client),
        llm_client=client,
        config=cfg,
        input_fn=lambda _: next(prompts_iter),
        output_fn=outputs.append,
    )
    assert len(history) == 2
    assert history[0].refused is False
    assert history[1].refused is True
    joined_out = "\n".join(outputs)
    assert "Up to 14 days ahead." in joined_out
    assert "[REFUSED]" in joined_out


def test_p12_rt01_compare_missing_responses_runs_agents_and_validates_bounds(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Slots reserve up to 14 days ahead.", encoding="utf-8")
    a0, a1 = _sample_agents()
    evals = [
        EvalCase(
            id="ans-001",
            category="answerable",
            subtype="factual",
            question="How far ahead can slots be reserved?",
            expected_facts=["14 days"],
            expected_sources=["guide.txt"],
            should_refuse=False,
        )
    ]
    cfg = _test_config(tmp_path)

    def _always_tie(messages, _schema):
        return {"winner": "tie", "reason": "Comparable."}

    fake = FakeLLM(
        responses=[
            json.dumps({"answer": "Slots reserve 14 days.", "sources": ["guide.txt"], "refused": False}),
            json.dumps({"answer": "Slots reserve up to 14 days ahead.", "sources": ["guide.txt"], "refused": False}),
            _always_tie,
            _always_tie,
        ]
    )
    client = LLMClient(
        config=cfg,
        chat_factory=lambda *_: fake,
        embeddings_factory=lambda *_: FakeEmbeddings(dim=16),
        clock=fake_clock,
    )
    with pytest.raises(ValueError, match="max_cases must be >= 1"):
        compare_agents(
            agent_a=a0,
            agent_b=a1,
            evals=evals,
            docs_dir=docs,
            llm_client=client,
            max_cases=0,
        )

    rep = compare_agents(
        agent_a=a0,
        agent_b=a1,
        evals=evals,
        docs_dir=docs,
        llm_client=client,
        config=cfg,
        out_dir=tmp_path / "cmp_live_inf",
    )
    assert rep.total_compared == 1
    assert rep.ties == 1
    assert client.usage.llm_calls == 4  # 2 agent runs + 2 pairwise swaps

    # CLI error handling for missing export / compare targets
    assert forge_main(["--export", str(tmp_path / "bad_exp"), "--run-dir", str(tmp_path / "missing")]) == 1
    assert forge_main(["--compare", "--run-dir", str(tmp_path / "missing")]) == 1
