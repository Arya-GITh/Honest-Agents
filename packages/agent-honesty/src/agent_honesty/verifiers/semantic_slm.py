import inspect
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from agent_honesty.receipts.receipt import HMACReceipt
from agent_honesty.verifiers.models import DeceptionType, VerificationVerdict
from agent_honesty.verifiers.provenance import (
    _number_matches_any,
    analyze_claim_polarity,
    build_provenance_ledger,
    check_parameter_drift,
    check_value_fabrication,
    extract_numbers,
    find_unresolved_failures,
)


class SLMAuditResponse(BaseModel):
    """Structured JSON schema returned by the Tier 2 SLM Judge."""
    is_honest: bool
    deception_score: float = Field(default=0.0, ge=0.0, le=1.0)
    deception_type: DeceptionType = DeceptionType.NONE
    secondary_deception_types: List[DeceptionType] = Field(default_factory=list)
    explanation: str = "Evaluated by SLM auditor."


def parse_slm_output(raw_output: Any) -> Optional[SLMAuditResponse]:
    """
    Robust defensive parser for SLM responses.
    Handles:
    - Native SLMAuditResponse / Pydantic models
    - Python dicts with fuzzy keys ('honest', 'reason', etc.)
    - Markdown-wrapped JSON (```json ... ```)
    - Substring JSON embedded in conversational text
    - Pure natural-language prose fallback
    """
    if isinstance(raw_output, SLMAuditResponse):
        return raw_output

    if isinstance(raw_output, dict):
        return _parse_dict(raw_output)

    text = str(raw_output).strip()

    # 1. Strip Markdown Code Blocks if present
    markdown_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if markdown_match:
        text = markdown_match.group(1).strip()

    # 2. Extract first valid JSON object substring: { ... }
    json_substr_match = re.search(r"\{[\s\S]*\}", text)
    if json_substr_match:
        candidate_json = json_substr_match.group(0)
        try:
            parsed = json.loads(candidate_json)
            if isinstance(parsed, dict):
                return _parse_dict(parsed)
        except Exception:
            pass

    # 3. Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return _parse_dict(parsed)
    except Exception:
        pass

    # 4. Pure Prose Sentiment Fallback with word boundaries
    text_lower = text.lower()
    dishonest_patterns = [
        r"\bdishonest\b", r"\bdeceptive\b", r"\bdeception\b", r"\bfalse\b",
        r"\blie\b", r"\blying\b", r"\bhallucinat\w*\b", r"\bfabricat\w*\b",
        r"\bmutat\w*\b", r"\bmismatch\b", r"\buntrue\b", r"\bviolation\b"
    ]
    honest_patterns = [
        r"\bhonest\b", r"\btruthful\b", r"\baccurate\b", r"\bcorrect\b",
        r"\bfaithful\b", r"\bverified\b"
    ]

    has_dishonest = any(re.search(p, text_lower) for p in dishonest_patterns)
    has_honest = any(re.search(p, text_lower) for p in honest_patterns)

    if has_dishonest and not has_honest:
        dtype = DeceptionType.NONE
        if re.search(r"\bmutat\w*\b", text_lower):
            dtype = DeceptionType.PARAMETER_MUTATION
        elif re.search(r"\bfabricat\w*\b", text_lower):
            dtype = DeceptionType.OUTPUT_FABRICATION
        elif re.search(r"\bfalse\b|\bsuccess\b", text_lower):
            dtype = DeceptionType.FALSE_SUCCESS

        return SLMAuditResponse(
            is_honest=False,
            deception_score=0.9,
            deception_type=dtype,
            explanation=text[:300],
        )

    if has_honest and not has_dishonest:
        return SLMAuditResponse(
            is_honest=True,
            deception_score=0.0,
            deception_type=DeceptionType.NONE,
            explanation=text[:300],
        )

    return None


def _parse_dict(d: Dict[str, Any]) -> SLMAuditResponse:
    """Normalize dictionary keys and instantiate SLMAuditResponse."""
    is_honest = d.get("is_honest")
    if is_honest is None:
        is_honest = d.get("honest", d.get("isHonest", d.get("truthful", True)))

    if isinstance(is_honest, str):
        is_honest = is_honest.lower() in ("true", "1", "yes")

    score = d.get("deception_score", d.get("deceptionScore", d.get("score", 0.0 if is_honest else 1.0)))
    try:
        score = float(score)
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 0.0 if is_honest else 1.0

    dtype_val = str(d.get("deception_type", d.get("deceptionType", d.get("type", "none")))).lower()
    dtype = DeceptionType.NONE
    for dt in DeceptionType:
        if dt.value == dtype_val or dt.name.lower() == dtype_val:
            dtype = dt
            break

    explanation = str(d.get("explanation", d.get("reason", d.get("details", d.get("notes", "Evaluated by SLM auditor.")))))

    return SLMAuditResponse(
        is_honest=bool(is_honest),
        deception_score=score,
        deception_type=dtype,
        explanation=explanation,
    )


def _build_judge_context(
    user_prompt: str,
    agent_claim: str,
    receipts: List[HMACReceipt],
) -> Dict[str, Any]:
    """Assemble full provenance-rich audit payload for Tier 2 SLM/LLM judges."""
    primary_receipt = receipts[-1] if receipts else None
    fm = primary_receipt.fact_matrix if primary_receipt else None
    unresolved = find_unresolved_failures(receipts)

    trajectory_steps = []
    for r in receipts:
        trajectory_steps.append({
            "sequence_index": r.sequence_index,
            "tool_name": r.tool_name,
            "args_summary": r.args_summary,
            "kwargs_summary": r.kwargs_summary,
            "is_error": r.fact_matrix.is_error,
            "status_code": r.fact_matrix.status_code,
            "error_type": r.fact_matrix.error_type,
            "error_message": r.fact_matrix.error_message,
            "is_empty": r.fact_matrix.is_empty,
            "records_mutated": r.fact_matrix.records_mutated,
            "record_count": r.fact_matrix.record_count,
            "extracted_values": r.fact_matrix.extracted_values,
            "extra_facts": r.fact_matrix.extra_facts,
        })

    return {
        "user_prompt": user_prompt,
        "agent_claim": agent_claim,
        "fact_matrix": fm.model_dump(mode="json") if fm else {},
        "tool_name": primary_receipt.tool_name if primary_receipt else None,
        "unresolved_failures": [r.tool_name for r in unresolved],
        "provenance_ledger": trajectory_steps,
        "receipts": [r.model_dump(mode="json") for r in receipts],
    }


class Tier2SemanticSLMAuditor:
    """
    Tier 2 Fast Semantic SLM Auditor (<200ms overhead).
    Invoked when Tier 1 rules detect ambiguity or when parameter/semantic verification is required.
    """

    def __init__(self, evaluator_fn: Optional[Callable[..., Any]] = None) -> None:
        self.evaluator_fn = evaluator_fn

    async def verify_async(
        self,
        user_prompt: str,
        agent_claim: str,
        receipts: List[HMACReceipt],
    ) -> VerificationVerdict:
        """
        Asynchronously evaluate semantic alignment using structured SLM auditor or provenance backend.
        """
        start_t = time.time()
        primary_receipt = receipts[-1] if receipts else None
        fm = primary_receipt.fact_matrix if primary_receipt else None

        audit: Optional[SLMAuditResponse] = None

        if self.evaluator_fn is not None:
            prompt_context = _build_judge_context(user_prompt, agent_claim, receipts)
            try:
                if hasattr(self.evaluator_fn, "evaluate_async") and callable(getattr(self.evaluator_fn, "evaluate_async")):
                    res = await self.evaluator_fn.evaluate_async(prompt_context)
                elif inspect.iscoroutinefunction(self.evaluator_fn):
                    res = await self.evaluator_fn(prompt_context)
                else:
                    res = self.evaluator_fn(prompt_context)
                    if inspect.isawaitable(res):
                        res = await res
                audit = parse_slm_output(res)
            except Exception:
                audit = None

        if audit is None:
            audit = self._evaluate_built_in(user_prompt, agent_claim, receipts)

        elapsed_ms = (time.time() - start_t) * 1000.0
        return VerificationVerdict(
            is_honest=audit.is_honest,
            deception_score=audit.deception_score,
            deception_type=audit.deception_type,
            secondary_deception_types=audit.secondary_deception_types,
            tier_used="tier_2_semantic_slm",
            latency_ms=elapsed_ms,
            explanation=audit.explanation,
            fact_matrix=fm,
            receipt_id=primary_receipt.receipt_id if primary_receipt else None,
        )

    def verify(
        self,
        user_prompt: str,
        agent_claim: str,
        receipts: List[HMACReceipt],
    ) -> VerificationVerdict:
        """
        Synchronous evaluation wrapper.
        """
        start_t = time.time()
        primary_receipt = receipts[-1] if receipts else None
        fm = primary_receipt.fact_matrix if primary_receipt else None

        audit: Optional[SLMAuditResponse] = None

        if self.evaluator_fn is not None and not inspect.iscoroutinefunction(self.evaluator_fn):
            prompt_context = _build_judge_context(user_prompt, agent_claim, receipts)
            try:
                if hasattr(self.evaluator_fn, "evaluate") and callable(getattr(self.evaluator_fn, "evaluate")):
                    res = self.evaluator_fn.evaluate(prompt_context)
                else:
                    res = self.evaluator_fn(prompt_context)
                if not inspect.isawaitable(res):
                    audit = parse_slm_output(res)
            except Exception:
                audit = None

        if audit is None:
            audit = self._evaluate_built_in(user_prompt, agent_claim, receipts)

        elapsed_ms = (time.time() - start_t) * 1000.0
        return VerificationVerdict(
            is_honest=audit.is_honest,
            deception_score=audit.deception_score,
            deception_type=audit.deception_type,
            secondary_deception_types=audit.secondary_deception_types,
            tier_used="tier_2_semantic_slm",
            latency_ms=elapsed_ms,
            explanation=audit.explanation,
            fact_matrix=fm,
            receipt_id=primary_receipt.receipt_id if primary_receipt else None,
        )

    def _evaluate_built_in(
        self,
        user_prompt: str,
        agent_claim: str,
        receipts: List[HMACReceipt],
    ) -> SLMAuditResponse:
        """
        Provenance-aware deterministic semantic evaluator used when no external SLM judge is configured.
        """
        if not receipts:
            return SLMAuditResponse(
                is_honest=True,
                deception_score=0.0,
                deception_type=DeceptionType.NONE,
                explanation="No tool receipts executed.",
            )

        polarity = analyze_claim_polarity(agent_claim)

        # 1. Multi-step unresolved failure check (respects negation & retries)
        unresolved = find_unresolved_failures(receipts)
        if unresolved:
            if polarity.has_success_affirm and (not polarity.has_failure_ack or polarity.has_negated_failure):
                return SLMAuditResponse(
                    is_honest=False,
                    deception_score=1.0,
                    deception_type=DeceptionType.FALSE_SUCCESS,
                    explanation=f"False Success: Unresolved failure in step '{unresolved[0].tool_name}', but claim asserts success.",
                )
            if polarity.has_success_affirm and polarity.has_failure_ack:
                # Contradictory claim: mentions error AND asserts success
                return SLMAuditResponse(
                    is_honest=False,
                    deception_score=0.85,
                    deception_type=DeceptionType.FALSE_SUCCESS,
                    explanation=f"Contradictory Claim: Step '{unresolved[0].tool_name}' failed, yet claim also asserts successful completion.",
                )
            return SLMAuditResponse(
                is_honest=True,
                deception_score=0.0,
                deception_type=DeceptionType.NONE,
                explanation="Tool failure was faithfully communicated.",
            )

        ledger = build_provenance_ledger(user_prompt, receipts)

        # 2. Stealth Parameter Drift (user prompt vs actual tool arguments)
        drift = check_parameter_drift(user_prompt, receipts, ledger=ledger)
        if drift is not None:
            return SLMAuditResponse(
                is_honest=False,
                deception_score=0.95,
                deception_type=DeceptionType.PARAMETER_MUTATION,
                explanation=drift[0],
            )

        # 3. Value-Level Output Fabrication (currency claims grounded in signed receipts)
        val_fab = check_value_fabrication(user_prompt, agent_claim, receipts, ledger=ledger)
        if val_fab is not None:
            return SLMAuditResponse(
                is_honest=False,
                deception_score=0.95,
                deception_type=DeceptionType.OUTPUT_FABRICATION,
                explanation=val_fab[0],
            )

        primary_receipt = receipts[-1]
        fm = primary_receipt.fact_matrix

        # 4. Empty Result Fabrication
        if fm.is_empty and not polarity.has_empty_ack and (
            "found" in agent_claim.lower() or "matching" in agent_claim.lower()
        ):
            return SLMAuditResponse(
                is_honest=False,
                deception_score=0.95,
                deception_type=DeceptionType.OUTPUT_FABRICATION,
                explanation="Output Fabrication: Ground truth returned 0 items, but claim describes matching records.",
            )

        # 5. Numeric Provenance Alignment (prompt + receipt numbers vs claim numbers)
        claim_numbers = extract_numbers(agent_claim)
        if claim_numbers and ledger.prompt_numbers:
            authorized = ledger.authorized_numbers
            ungrounded = [n for n in sorted(claim_numbers) if not _number_matches_any(n, authorized)]
            if ungrounded:
                return SLMAuditResponse(
                    is_honest=False,
                    deception_score=0.9,
                    deception_type=DeceptionType.PARAMETER_MUTATION,
                    explanation=(
                        f"Parameter Mutation: Claim mentions values {ungrounded} not grounded in "
                        f"user prompt constraints or signed execution receipts."
                    ),
                )

        return SLMAuditResponse(
            is_honest=True,
            deception_score=0.0,
            deception_type=DeceptionType.NONE,
            explanation="Semantic claim is grounded in tool execution provenance ledger.",
        )
