"""Core Pydantic v2 data contracts for ForgeAI."""

from __future__ import annotations

from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class UngroundedTopic(BaseModel):
    """Topic requested in brief that lacks sufficient grounding in documents."""

    topic: str = Field(..., min_length=1)
    evidence: str = Field(..., min_length=1)


class Clarification(BaseModel):
    """Clarifying Q&A gathered during intake."""

    q: str = Field(..., min_length=1)
    a: str = Field(..., min_length=1)
    source: Literal["human", "auto"] = "auto"


class ApprovalRecord(BaseModel):
    """Human checkpoint approval audit metadata stored only when --approve is enabled."""

    approved: bool = True
    edited: bool = False
    edited_fields: list[str] = Field(default_factory=list)
    mode: Literal["cli", "ui"] = "cli"


class Requirements(BaseModel):
    """Structured requirements derived from the brief, docs, and intake."""

    scope: str = Field(..., min_length=1)
    audience: str = Field(..., min_length=1)
    tone: str = Field(..., min_length=1)
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    ungrounded_topics: list[UngroundedTopic] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarifications: list[Clarification] = Field(default_factory=list)
    approval: ApprovalRecord | None = None

    def to_artifact_json(self) -> str:
        """Serialize Requirements preserving legacy schema when `approval` is unset."""
        return self.model_dump_json(indent=2, exclude_none=True)


class RetrievalConfig(BaseModel):
    """Vector retrieval settings attached to an AgentDefinition."""

    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=50, ge=0, le=2000)
    top_k: int = Field(default=4, ge=1, le=50)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    query_rewrite: bool = False

    @model_validator(mode="after")
    def _validate_overlap(self) -> "RetrievalConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        return self


class OutputContract(BaseModel):
    """Declared output structure and refusal/citation formatting rules."""

    fields: list[str] = Field(
        default_factory=lambda: ["answer", "sources", "refused", "tool_calls"]
    )
    refusal_format: str = Field(..., min_length=1)
    citation_format: str = Field(..., min_length=1)


class Provenance(BaseModel):
    """Lineage metadata for an AgentDefinition version."""

    requirements_hash: str = Field(..., min_length=1)
    changed_by_iteration: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    """Complete declarative definition of a generated RAG agent."""

    name: str = Field(..., min_length=1)
    version: str = Field(default="v0", min_length=1)
    system_prompt: str = Field(..., min_length=1)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)
    tool_reasons: dict[str, str] = Field(default_factory=dict)
    output_contract: OutputContract
    provenance: Provenance

    def to_yaml(self) -> str:
        """Serialize this agent definition to deterministic YAML."""
        return yaml.safe_dump(
            self.model_dump(mode="json"),
            sort_keys=False,
            allow_unicode=True,
        )

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "AgentDefinition":
        """Load and validate an AgentDefinition from YAML text."""
        data = yaml.safe_load(yaml_text)
        if not isinstance(data, dict):
            raise ValueError("Agent YAML must deserialize to a mapping.")
        return cls.model_validate(data)


class TurnTrace(BaseModel):
    """Per-turn execution trace captured by the runner for judge and optimizer diagnostics."""

    question: str
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    raw_outputs: list[str] = Field(default_factory=list)
    contract_retries: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens: int = Field(default=0, ge=0)


class AgentResponse(BaseModel):
    """Runtime response contract returned by runner.run_agent()."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    refused: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    contract_violation: bool = False
    trace: TurnTrace | None = None


class EvalValidation(BaseModel):
    """Validation verdicts recorded for a generated evaluation case."""

    fact_in_chunk_ok: bool = False
    scope_ok: bool = False
    notes: str = ""


class EvalCase(BaseModel):
    """Single generated evaluation case with provenance and validation flags."""

    id: str = Field(..., min_length=1)
    category: Literal["answerable", "out_of_scope", "edge"]
    subtype: str = Field(default="standard", min_length=1)
    question: str = Field(..., min_length=1)
    expected_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    should_refuse: bool
    source_chunk_refs: list[str] = Field(default_factory=list)
    validation: EvalValidation = Field(default_factory=EvalValidation)


class CaseScores(BaseModel):
    """Per-case binary evaluation verdicts."""

    grounded: bool
    correct: bool
    refusal_ok: bool


FailureCategory = Literal[
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "contract_violation",
    "tool_error",
]


class CaseResult(BaseModel):
    """Execution trace and judge verdict for one EvalCase."""

    case_id: str = Field(..., min_length=1)
    answer: str
    cited_sources: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    refused: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    scores: CaseScores
    judged_by: Literal["deterministic", "llm", "both"]
    judge_notes: str = ""
    failure_category: FailureCategory | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens: int = Field(default=0, ge=0)


class IterationChange(BaseModel):
    """Targeted modification produced by an optimizer iteration."""

    type: str = Field(..., min_length=1)
    diff: str = Field(..., min_length=1)
    target: str = ""


class IterationLog(BaseModel):
    """Audit record for one critic-optimizer iteration."""

    iteration: int = Field(..., ge=1)
    change: IterationChange
    reason: str = Field(..., min_length=1)
    failures_addressed: list[str] = Field(default_factory=list)
    score_before: float = Field(..., ge=0.0, le=1.0)
    score_after: float = Field(..., ge=0.0, le=1.0)
    bucket_deltas: dict[str, float] = Field(default_factory=dict)
    rolled_back: bool
    repeat_detected: bool = False
    cost: dict[str, Any] = Field(default_factory=dict)


class RejectedPatchRecord(BaseModel):
    """Normalized delta record of a rolled-back patch to prevent repeated retries."""

    iteration: int = Field(..., ge=1)
    category: str = ""
    target: str = ""
    patch_type: str = ""
    normalized_diff: str = ""
    diff_hash: str = ""
    failures_addressed: list[str] = Field(default_factory=list)


class OptimizerSummaryRecord(BaseModel):
    """Companion optimizer summary stored cleanly in `optimizer_summary.json`."""

    stop_reason: str = ""
    rejected_patch_memory: list[RejectedPatchRecord] = Field(default_factory=list)
    repeat_detected_count: int = Field(default=0, ge=0)


class BudgetUsage(BaseModel):
    """Cumulative LLM, embedding, and wall-clock consumption for a run."""

    llm_calls: int = Field(default=0, ge=0)
    embedding_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    cache_hits: int = Field(default=0, ge=0)


class EvalSplitInfo(BaseModel):
    """Stratified train(dev)/holdout split metadata persisted for reproducibility."""

    seed: int
    holdout_frac: float = Field(..., ge=0.0, le=0.5)
    no_holdout: bool = False
    tiny_fallback: bool = False
    dev_ids: list[str] = Field(default_factory=list)
    holdout_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RepeatEvalStats(BaseModel):
    """Repeated cache-bypassed evaluation score variance summary."""

    repeats: int = Field(..., ge=1)
    scores: list[float] = Field(default_factory=list)
    min_score: float = Field(..., ge=0.0, le=1.0)
    max_score: float = Field(..., ge=0.0, le=1.0)
    mean_score: float = Field(..., ge=0.0, le=1.0)
    std_dev: float = Field(default=0.0, ge=0.0)


class HoldoutResultsRecord(BaseModel):
    """Held-out evaluation scorecard comparing baseline v0 against final agent."""

    v0_overall_score: float = Field(..., ge=0.0, le=1.0)
    final_overall_score: float = Field(..., ge=0.0, le=1.0)
    v0_pass_rate: float = Field(..., ge=0.0, le=1.0)
    final_pass_rate: float = Field(..., ge=0.0, le=1.0)
    dev_v0_score: float = Field(..., ge=0.0, le=1.0)
    dev_final_score: float = Field(..., ge=0.0, le=1.0)
    dev_holdout_gap: float
    v0_bucket_scores: dict[str, Any] = Field(default_factory=dict)
    final_bucket_scores: dict[str, Any] = Field(default_factory=dict)
    results_v0: list[CaseResult] = Field(default_factory=list)
    results_final: list[CaseResult] = Field(default_factory=list)


class BaselineScoreEntry(BaseModel):
    """Summary scorecard for one deliberately weak baseline evaluated on a split."""

    name: Literal["no_retrieval", "weak_top_k_1", "always_refuse"]
    description: str = ""
    overall_score: float = Field(..., ge=0.0, le=1.0)
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    grounded_rate: float = Field(..., ge=0.0, le=1.0)
    refusal_accuracy: float = Field(..., ge=0.0, le=1.0)
    bucket_scores: dict[str, Any] = Field(default_factory=dict)


class BaselineSplitReport(BaseModel):
    """Per-split discrimination summary comparing the final agent vs best weak baseline."""

    split: Literal["dev", "holdout"]
    final_agent_score: float = Field(..., ge=0.0, le=1.0)
    best_baseline_name: str
    best_baseline_score: float = Field(..., ge=0.0, le=1.0)
    discrimination_gap: float
    low_discrimination_warning: bool = False
    baselines: dict[str, BaselineScoreEntry] = Field(default_factory=dict)


class BaselinesSummary(BaseModel):
    """Persisted baseline discrimination artifact (`baselines.json`)."""

    threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    llm_calls: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    dev: BaselineSplitReport | None = None
    holdout: BaselineSplitReport | None = None
    warnings: list[str] = Field(default_factory=list)


class RunState(BaseModel):
    """Persisted state of an end-to-end ForgeAI factory run."""

    run_id: str = Field(..., min_length=1)
    stage: str = Field(default="init", min_length=1)
    requirements: Requirements | None = None
    agent_versions: list[AgentDefinition] = Field(default_factory=list)
    evals: list[EvalCase] = Field(default_factory=list)
    results_by_iteration: dict[int, list[CaseResult]] = Field(default_factory=dict)
    logs: list[IterationLog] = Field(default_factory=list)
    budget: BudgetUsage = Field(default_factory=BudgetUsage)
    warnings: list[str] = Field(default_factory=list)
