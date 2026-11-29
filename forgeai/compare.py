"""Phase 12 stretch: blind order-randomized pairwise comparator between two agent versions."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient, redact_secrets
from forgeai.rag import RAGIndex
from forgeai.runner import load_agent_definition, run_agent
from forgeai.schemas import AgentDefinition, EvalCase
from forgeai.stages.judge import compare_pairwise


class PairwiseCaseOutcome(BaseModel):
    """Result of blind swapped A/B evaluation for one EvalCase."""

    case_id: str
    question: str
    winner: Literal["a", "b", "tie"]
    agreed_under_swap: bool
    rationale: str


class AgentComparisonReport(BaseModel):
    """Aggregate blind pairwise comparison statistics between agent A and agent B."""

    agent_a_name: str
    agent_a_version: str
    agent_b_name: str
    agent_b_version: str
    total_compared: int
    a_wins: int
    b_wins: int
    ties: int
    swap_agreement_rate: float
    cases: list[PairwiseCaseOutcome] = Field(default_factory=list)
    markdown_path: Path | None = None


def _render_comparison_markdown(report: AgentComparisonReport) -> str:
    lines: list[str] = [
        "# ForgeAI Blind Pairwise Comparison",
        "",
        f"- **Agent A**: `{report.agent_a_name}` (`{report.agent_a_version}`)",
        f"- **Agent B**: `{report.agent_b_name}` (`{report.agent_b_version}`)",
        f"- **Total Compared**: `{report.total_compared}`",
        f"- **Scoreboard**: Agent A wins=`{report.a_wins}`, Agent B wins=`{report.b_wins}`, Ties=`{report.ties}`",
        f"- **Position-Swap Agreement Rate**: `{report.swap_agreement_rate:.4f}`",
        "",
        "| Case ID | Winner | Swap Agreed | Rationale |",
        "|---|---|---:|---|",
    ]
    for item in report.cases:
        w_label = (
            f"A ({report.agent_a_version})"
            if item.winner == "a"
            else (f"B ({report.agent_b_version})" if item.winner == "b" else "Tie")
        )
        rat = redact_secrets(item.rationale).replace("|", "/")[:140]
        lines.append(
            f"| `{item.case_id}` | {w_label} | {item.agreed_under_swap} | {rat} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_agents(
    *,
    agent_a: AgentDefinition,
    agent_b: AgentDefinition,
    evals: list[EvalCase],
    docs_dir: Path | str,
    llm_client: LLMClient,
    config: ForgeConfig | None = None,
    rag_index: RAGIndex | None = None,
    responses_a: dict[str, str] | None = None,
    responses_b: dict[str, str] | None = None,
    out_dir: Path | str | None = None,
    max_cases: int | None = None,
) -> AgentComparisonReport:
    """Compare two AgentDefinitions head-to-head using blind swapped JUDGE_MODEL calls."""
    if max_cases is not None and max_cases < 1:
        raise ValueError("max_cases must be >= 1.")
    active_cfg = config or llm_client.config
    target_cases = list(evals[:max_cases]) if max_cases is not None else list(evals)
    rng = random.Random(active_cfg.seed)

    ans_a = dict(responses_a or {})
    ans_b = dict(responses_b or {})

    missing_for_a = [c for c in target_cases if c.id not in ans_a]
    missing_for_b = [c for c in target_cases if c.id not in ans_b]

    idx_a = rag_index
    if missing_for_a and idx_a is None:
        idx_a = RAGIndex.from_directory(
            docs_dir,
            embeddings=llm_client,
            chunk_size=agent_a.retrieval.chunk_size,
            chunk_overlap=agent_a.retrieval.chunk_overlap,
        )
    for case in missing_for_a:
        resp = run_agent(
            agent_a,
            case.question,
            rag_index=idx_a,
            docs_dir=docs_dir,
            llm_client=llm_client,
            config=active_cfg,
        )
        ans_a[case.id] = resp.answer

    idx_b = rag_index
    if missing_for_b:
        if (
            idx_a is not None
            and agent_b.retrieval.chunk_size == agent_a.retrieval.chunk_size
            and agent_b.retrieval.chunk_overlap == agent_a.retrieval.chunk_overlap
        ):
            idx_b = idx_a
        elif idx_b is None:
            idx_b = RAGIndex.from_directory(
                docs_dir,
                embeddings=llm_client,
                chunk_size=agent_b.retrieval.chunk_size,
                chunk_overlap=agent_b.retrieval.chunk_overlap,
            )
    for case in missing_for_b:
        resp = run_agent(
            agent_b,
            case.question,
            rag_index=idx_b,
            docs_dir=docs_dir,
            llm_client=llm_client,
            config=active_cfg,
        )
        ans_b[case.id] = resp.answer

    outcomes: list[PairwiseCaseOutcome] = []
    a_wins = 0
    b_wins = 0
    ties = 0
    agreed_count = 0

    for case in target_cases:
        flip = rng.random() < 0.5
        raw_a = ans_a[case.id]
        raw_b = ans_b[case.id]
        if not flip:
            res = compare_pairwise(
                question=case.question,
                response_a=raw_a,
                response_b=raw_b,
                llm_client=llm_client,
            )
            winner_map = {"A": "a", "B": "b", "tie": "tie"}
        else:
            res = compare_pairwise(
                question=case.question,
                response_a=raw_b,
                response_b=raw_a,
                llm_client=llm_client,
            )
            winner_map = {"A": "b", "B": "a", "tie": "tie"}

        mapped = winner_map[str(res["winner"])]
        agreed = bool(res["agreed"])
        if agreed:
            agreed_count += 1
        if mapped == "a":
            a_wins += 1
        elif mapped == "b":
            b_wins += 1
        else:
            ties += 1

        fwd_reason = str((res.get("forward") or {}).get("reason", "")).strip()
        if not agreed:
            rationale_txt = f"Position-swap disagreement -> tie ({fwd_reason})" if fwd_reason else "Position-swap disagreement -> tie"
        else:
            rationale_txt = fwd_reason or "Equivalent."

        outcomes.append(
            PairwiseCaseOutcome(
                case_id=case.id,
                question=case.question,
                winner=mapped,  # type: ignore[arg-type]
                agreed_under_swap=agreed,
                rationale=rationale_txt,
            )
        )

    total = len(outcomes)
    md_path: Path | None = None
    report = AgentComparisonReport(
        agent_a_name=agent_a.name,
        agent_a_version=agent_a.version,
        agent_b_name=agent_b.name,
        agent_b_version=agent_b.version,
        total_compared=total,
        a_wins=a_wins,
        b_wins=b_wins,
        ties=ties,
        swap_agreement_rate=round(agreed_count / total, 4) if total else 1.0,
        cases=outcomes,
    )

    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        md_path = target / "comparison.md"
        report = report.model_copy(update={"markdown_path": md_path})
        md_path.write_text(_render_comparison_markdown(report), encoding="utf-8")
        (target / "comparison.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

    return report


def _load_responses_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "case_id" in item and isinstance(item.get("response"), dict):
                out[str(item["case_id"])] = str(item["response"].get("answer", ""))
    return out


def compare_run_versions(
    *,
    run_dir: Path | str,
    llm_client: LLMClient | None = None,
    config: ForgeConfig | None = None,
    out_dir: Path | str | None = None,
    max_cases: int | None = None,
) -> AgentComparisonReport:
    """Compare `agent_v0.yaml` vs `agent_final.yaml` inside an existing ForgeAI run directory."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory not found: '{root}'.")
    a0_path = root / "agent_v0.yaml"
    af_path = root / "agent_final.yaml"
    evals_path = root / "evals.json"
    if not (a0_path.is_file() and af_path.is_file() and evals_path.is_file()):
        raise FileNotFoundError(
            f"Run directory '{root}' must contain agent_v0.yaml, agent_final.yaml, and evals.json."
        )

    agent_a = load_agent_definition(a0_path)
    agent_b = load_agent_definition(af_path)
    evals = [
        EvalCase.model_validate(item)
        for item in json.loads(evals_path.read_text(encoding="utf-8"))
    ]

    docs_dir = ""
    for meta_file in (root / "run_meta.json", root / "checkpoint.json"):
        if meta_file.is_file():
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("docs_dir"):
                docs_dir = str(data["docs_dir"])
                break

    resp_a = _load_responses_map(root / "responses_iter_0.json")
    final_iter = int(agent_b.provenance.changed_by_iteration)
    resp_b = _load_responses_map(root / f"responses_iter_{final_iter}.json")

    active_cfg = config or (llm_client.config if llm_client is not None else ForgeConfig.from_env())
    client = llm_client or LLMClient(config=active_cfg)
    target_out = Path(out_dir) if out_dir is not None else root

    return compare_agents(
        agent_a=agent_a,
        agent_b=agent_b,
        evals=evals,
        docs_dir=docs_dir or ".",
        llm_client=client,
        config=active_cfg,
        responses_a=resp_a,
        responses_b=resp_b,
        out_dir=target_out,
        max_cases=max_cases,
    )
