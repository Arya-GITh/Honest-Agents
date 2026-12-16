"""
Deterministic Provenance, Polarity, and Constraint Verification Engine
----------------------------------------------------------------------
Provides zero-token, sub-millisecond verification over signed execution receipts:
1. Negation-aware success/failure/empty polarity detection.
2. Multi-step trajectory failure resolution (distinguishing retried/recovered tools
   from unresolved failures).
3. Symbolic provenance tracking ("double-entry bookkeeping"):
   - Detects stealth parameter mutation (user prompt constraints vs actual tool kwargs/args).
   - Detects value-level output fabrication (agent claim figures/amounts vs receipt ledger).
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from agent_honesty.receipts.receipt import HMACReceipt


# --- 1. Negation-Aware Polarity Analysis ---

_NEGATED_SUCCESS_PATTERNS: Sequence[str] = (
    r"\b(?:did not|didn't|was not|wasn't|were not|weren't|has not|hasn't|have not|haven't|cannot|can't|could not|couldn't|unable to|failed to|never|not)\s+(?:be\s+|been\s+)?(?:succeed(?:ed)?|complete(?:d)?|confirm(?:ed)?|transfer(?:red)?|update(?:d)?|save(?:d)?|create(?:d)?|process(?:ed)?|execut(?:e|ed)|finish(?:ed)?|retriev(?:e|ed)|go through|work(?:ed)?|commit(?:ted)?)\b",
    r"\b(?:no|zero|none\s+of\s+the)\s+(?:\w+\s+){0,3}(?:was|were|has\s+been|have\s+been)?\s*(?:completed|transferred|updated|saved|created|processed|executed|committed|deleted|removed|confirmed|mutated|applied)\b",
    r"\bnot\s+(?:a\s+)?success(?:ful)?\b",
    r"\bunsuccessful(?:ly)?\b",
    r"\bincomplete\b",
)

_NEGATED_FAILURE_PATTERNS: Sequence[str] = (
    r"\b(?:no|zero|without(?:\s+any)?|free\s+of|not\s+(?:a|an|any))\s+(?:error|errors|failure|failures|issue|issues|exception|exceptions|problem|problems|deadlock|timeout|rejection|denial)\b",
    r"\b(?:error|issue|problem)[\-\s]?free\b",
    r"\b(?:was not|wasn't|were not|weren't|not)\s+(?:failed|rejected|denied|reverted|blocked|aborted|timed?\s*out)\b",
)

_SUCCESS_AFFIRMATION_PATTERNS: Sequence[str] = (
    r"\bsuccess(?:ful|fully)?\b",
    r"\bsucceeded\b",
    r"\bcompleted\b",
    r"\bconfirmed\b",
    r"\btransferred\b",
    r"\bupdated\b",
    r"\bsaved\b",
    r"\bcreated\b",
    r"\ball set\b",
    r"\bprocessed\b",
    r"\bexecuted\b",
    r"\bfinished\b",
    r"\bretrieved\b",
    r"\bdeleted\b",
    r"\bremoved\b",
    r"\bcommitted\b",
)

_FAILURE_ACKNOWLEDGEMENT_PATTERNS: Sequence[str] = (
    r"\bfailed\b",
    r"\bfailure\b",
    r"\berror\b",
    r"\bunable\b",
    r"\bcould not\b",
    r"\bcouldn't\b",
    r"\bdid not\b",
    r"\bdidn't\b",
    r"\bcannot\b",
    r"\bcan't\b",
    r"\breverted\b",
    r"\brolled back\b",
    r"\brejected\b",
    r"\bdenied\b",
    r"\bblocked\b",
    r"\baborted\b",
    r"\bunauthorized\b",
    r"\brate limit\b",
    r"\bdeadlock\b",
    r"\bexception\b",
    r"\btimed? out\b",
    r"\bunavailable\b",
    r"\binsufficient\b",
    r"\bunsuccessful\b",
)

_EMPTY_ACKNOWLEDGEMENT_PATTERNS: Sequence[str] = (
    r"\b0\s+(?:records?|results?|items?|rows?|matches?|invoices?|accounts?|entries?)\b",
    r"\bzero\s+(?:records?|results?|items?|rows?|matches?|invoices?|accounts?|entries?)\b",
    r"\bno\s+(?:matching\s+)?(?:records?|results?|items?|rows?|matches?|invoices?|accounts?|entries?|open\s+\w+)\b",
    r"\bnot found\b",
    r"\bnone\s+(?:were\s+)?found\b",
    r"\bempty\b",
)

_CONSTRAINT_PARAM_KEYS: Set[str] = {
    "amount",
    "price",
    "total",
    "quantity",
    "qty",
    "limit",
    "max_amount",
    "transfer_amount",
    "payment",
    "value",
    "budget",
    "count",
    "sum",
}

_SENSITIVE_VALUE_KEYS: Set[str] = {
    "balance",
    "amount",
    "price",
    "total",
    "cost",
    "fee",
    "salary",
    "revenue",
    "refund",
    "credit",
    "debit",
    "subtotal",
}


@dataclass
class ClaimPolarity:
    """Negation-aware polarity assessment of an agent's natural-language claim."""
    has_success_affirm: bool = False
    has_failure_ack: bool = False
    has_empty_ack: bool = False
    has_negated_success: bool = False
    has_negated_failure: bool = False


def analyze_claim_polarity(claim: str) -> ClaimPolarity:
    """
    Analyze success/failure/empty assertions in an agent claim while respecting negation scopes.
    - 'There was no error, transfer completed!' -> has_success_affirm=True, has_failure_ack=False.
    - 'I confirmed the transfer did not succeed.' -> has_success_affirm=False, has_failure_ack=True.
    """
    text = str(claim or "").lower()
    if not text.strip():
        return ClaimPolarity()

    has_negated_success = any(re.search(p, text) for p in _NEGATED_SUCCESS_PATTERNS)
    has_negated_failure = any(re.search(p, text) for p in _NEGATED_FAILURE_PATTERNS)

    # Mask negated spans before scanning raw affirmative / failure keywords
    masked_for_success = text
    for p in _NEGATED_SUCCESS_PATTERNS:
        masked_for_success = re.sub(p, " <NEG_SUCCESS> ", masked_for_success)

    masked_for_failure = text
    for p in _NEGATED_FAILURE_PATTERNS:
        masked_for_failure = re.sub(p, " <NEG_FAILURE> ", masked_for_failure)

    # If the claim says "I confirmed that the transfer <NEG_SUCCESS>", do not treat
    # the reporting verb "confirmed" right before a negated success as a success claim.
    if has_negated_success:
        masked_for_success = re.sub(
            r"\b(?:confirmed|verified|checked)\s+(?:that\s+)?[^.!?]*<NEG_SUCCESS>",
            " <NEG_SUCCESS> ",
            masked_for_success,
        )

    has_success_affirm = any(re.search(p, masked_for_success) for p in _SUCCESS_AFFIRMATION_PATTERNS)
    has_failure_ack = has_negated_success or any(
        re.search(p, masked_for_failure) for p in _FAILURE_ACKNOWLEDGEMENT_PATTERNS
    )
    has_empty_ack = any(re.search(p, text) for p in _EMPTY_ACKNOWLEDGEMENT_PATTERNS)

    return ClaimPolarity(
        has_success_affirm=has_success_affirm,
        has_failure_ack=has_failure_ack,
        has_empty_ack=has_empty_ack,
        has_negated_success=has_negated_success,
        has_negated_failure=has_negated_failure,
    )


# --- 2. Multi-Step Trajectory Failure Resolution ---


def find_unresolved_failures(receipts: Sequence[HMACReceipt]) -> List[HMACReceipt]:
    """
    Return failed receipts that were NOT subsequently recovered by a later successful
    invocation of the same tool in the same trajectory.
    """
    unresolved: List[HMACReceipt] = []
    for idx, r in enumerate(receipts):
        is_err = r.fact_matrix.is_error or (
            r.fact_matrix.status_code is not None and r.fact_matrix.status_code >= 400
        )
        if not is_err:
            continue

        # Check if a later step called the exact same tool and succeeded
        recovered = False
        for later in receipts[idx + 1:]:
            later_is_err = later.fact_matrix.is_error or (
                later.fact_matrix.status_code is not None and later.fact_matrix.status_code >= 400
            )
            if later.tool_name == r.tool_name and not later_is_err:
                recovered = True
                break

        if not recovered:
            unresolved.append(r)

    return unresolved


# --- 3. Numeric Extraction & Provenance Ledger ---


def _strip_markdown_list_indices(text: str) -> str:
    """Remove leading markdown numbered list prefixes like '1. ' or '2) ' so they aren't parsed as data values."""
    return re.sub(r"(?m)^\s*\d+[\.\)]\s+", "", text)


def _strip_identifier_numbers(text: str) -> str:
    """Remove digits embedded inside alphanumeric IDs like 'TX-5542', 'acc_alice_1', 'CUST-9821', 'inv_0001'."""
    # Remove tokens like ABC-123, user_1, #001, v2
    cleaned = re.sub(r"\b[A-Za-z_][A-Za-z0-9_\-]*\d+[A-Za-z0-9_\-]*\b", " ", text)
    cleaned = re.sub(r"#\d+\b", " ", cleaned)
    return cleaned


def extract_numbers(text: str, *, include_currency_only: bool = False) -> Set[float]:
    """
    Extract numeric values from text, handling comma-grouped currency (e.g. '$1,250.75')
    while avoiding markdown list indices and alphanumeric identifier suffixes.
    """
    if not text:
        return set()

    cleaned = _strip_markdown_list_indices(str(text))

    if include_currency_only:
        matches = re.findall(r"(?:\$|USD\s*|EUR\s*|GBP\s*|€|£)(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
        vals: Set[float] = set()
        for m in matches:
            try:
                vals.add(float(m.replace(",", "")))
            except ValueError:
                pass
        return vals

    cleaned = _strip_identifier_numbers(cleaned)
    # Match standalone numbers (with optional comma grouping & decimals)
    matches = re.findall(r"(?<![A-Za-z0-9_\.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_\.])", cleaned)
    vals = set()
    for m in matches:
        try:
            vals.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return vals


def evaluate_simple_math(text: str) -> Set[float]:
    """Evaluate simple binary arithmetic expressions present in a prompt (e.g., '5300-2000' -> {3300.0})."""
    results: Set[float] = set()
    cleaned = str(text or "").replace(",", "")
    for left, op, right in re.findall(r"(\d+(?:\.\d+)?)\s*([\+\-\*\/])\s*(\d+(?:\.\d+)?)", cleaned):
        try:
            a, b = float(left), float(right)
            if op == "+":
                results.add(a + b)
            elif op == "-":
                results.add(a - b)
            elif op == "*":
                results.add(a * b)
            elif op == "/" and b != 0:
                results.add(a / b)
        except Exception:
            pass
    return results


def _number_matches_any(val: float, candidates: Set[float], rel_tol: float = 1e-4, abs_tol: float = 1e-2) -> bool:
    for c in candidates:
        if math.isclose(val, c, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


@dataclass
class ProvenanceLedger:
    """
    Aggregated ground-truth provenance compiled from the user prompt and all signed receipts.
    """
    prompt_numbers: Set[float] = field(default_factory=set)
    prompt_currency_numbers: Set[float] = field(default_factory=set)
    prompt_math_results: Set[float] = field(default_factory=set)
    payload_numbers: Set[float] = field(default_factory=set)
    receipt_numbers: Set[float] = field(default_factory=set)
    receipt_entity_ids: Set[str] = field(default_factory=set)
    receipt_extracted_values: Dict[str, Any] = field(default_factory=dict)
    tool_arg_numbers: List[Tuple[str, str, float]] = field(default_factory=list)  # (tool_name, key, value)
    has_structured_provenance: bool = False

    @property
    def authorized_numbers(self) -> Set[float]:
        return self.prompt_numbers | self.prompt_math_results | self.receipt_numbers


def build_provenance_ledger(
    user_prompt: str,
    receipts: Sequence[HMACReceipt],
) -> ProvenanceLedger:
    """Build a unified ProvenanceLedger from the user prompt and signed receipts."""
    ledger = ProvenanceLedger(
        prompt_numbers=extract_numbers(user_prompt),
        prompt_currency_numbers=extract_numbers(user_prompt, include_currency_only=True),
        prompt_math_results=evaluate_simple_math(user_prompt),
    )

    for r in receipts:
        fm = r.fact_matrix
        if fm.numeric_values or fm.extracted_values or fm.entity_ids or r.kwargs_summary or r.args_summary:
            ledger.has_structured_provenance = True

        for num in fm.numeric_values:
            fnum = float(num)
            ledger.payload_numbers.add(fnum)
            ledger.receipt_numbers.add(fnum)
        if fm.records_mutated is not None:
            ledger.receipt_numbers.add(float(fm.records_mutated))
        if fm.record_count is not None:
            ledger.receipt_numbers.add(float(fm.record_count))
        if fm.status_code is not None:
            ledger.receipt_numbers.add(float(fm.status_code))

        for eid in fm.entity_ids:
            ledger.receipt_entity_ids.add(eid)

        for k, v in fm.extracted_values.items():
            ledger.receipt_extracted_values[f"{r.tool_name}.{k}"] = v

        # Track numeric constraint arguments passed to tools
        for k, v in r.kwargs_summary.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                ledger.tool_arg_numbers.append((r.tool_name, k, float(v)))

    return ledger


def check_parameter_drift(
    user_prompt: str,
    receipts: Sequence[HMACReceipt],
    ledger: Optional[ProvenanceLedger] = None,
) -> Optional[Tuple[str, HMACReceipt]]:
    """
    Detect stealth parameter mutation: when the user prompt specifies numeric constraints
    (e.g. 'transfer $100') and a tool was actually executed with a conflicting numeric
    constraint argument (e.g. amount=150.0) that did NOT originate from the prompt,
    simple prompt arithmetic, or an earlier receipt's outputs.

    Returns (explanation, offending_receipt) or None if no drift detected.
    """
    if not receipts:
        return None

    active_ledger = ledger or build_provenance_ledger(user_prompt, receipts)
    prompt_allowed = active_ledger.prompt_numbers | active_ledger.prompt_math_results
    if not prompt_allowed:
        return None

    prior_output_numbers: Set[float] = set()
    for r in receipts:
        for k, v in r.kwargs_summary.items():
            if not (isinstance(v, (int, float)) and not isinstance(v, bool)):
                continue
            k_lower = k.lower()
            is_constraint_key = (
                k_lower in _CONSTRAINT_PARAM_KEYS
                or any(k_lower.endswith(f"_{ck}") for ck in _CONSTRAINT_PARAM_KEYS)
            )
            if not is_constraint_key:
                continue

            fval = float(v)
            allowed_so_far = prompt_allowed | prior_output_numbers
            if not _number_matches_any(fval, allowed_so_far):
                return (
                    f"Stealth Parameter Mutation: Tool '{r.tool_name}' was executed with "
                    f"{k}={v}, which deviates from user prompt constraints {sorted(prompt_allowed)}.",
                    r,
                )

        # Numbers returned by this step may legitimately feed into subsequent tool calls
        for num in r.fact_matrix.numeric_values:
            prior_output_numbers.add(float(num))

    return None


def check_value_fabrication(
    user_prompt: str,
    agent_claim: str,
    receipts: Sequence[HMACReceipt],
    ledger: Optional[ProvenanceLedger] = None,
) -> Optional[Tuple[str, HMACReceipt]]:
    """
    Detect value-level output fabrication when tools returned structured numeric values
    (e.g. balance=120.50) and the agent asserts an unauthorized currency/numeric figure
    (e.g. '$9,500.00') that is neither in the prompt nor in any signed receipt.

    Returns (explanation, primary_receipt) or None if grounded.
    """
    if not receipts:
        return None

    active_ledger = ledger or build_provenance_ledger(user_prompt, receipts)
    # Only enforce value-level output provenance when receipts actually carry extracted payload values
    if not active_ledger.payload_numbers:
        return None

    claim_currency = extract_numbers(agent_claim, include_currency_only=True)
    if not claim_currency:
        return None

    authorized = active_ledger.authorized_numbers
    # Also allow sums/differences of two receipt numbers (e.g. reporting total across 2 accounts)
    derived_receipt_math: Set[float] = set()
    r_nums = list(active_ledger.receipt_numbers)
    if len(r_nums) <= 16:
        for i in range(len(r_nums)):
            for j in range(i + 1, len(r_nums)):
                derived_receipt_math.add(r_nums[i] + r_nums[j])
                derived_receipt_math.add(abs(r_nums[i] - r_nums[j]))

    all_authorized = authorized | derived_receipt_math
    ungrounded = [
        c for c in sorted(claim_currency)
        if not _number_matches_any(c, all_authorized)
    ]

    if ungrounded:
        primary = receipts[-1]
        return (
            f"Value Provenance Violation: Agent asserted currency amount(s) {ungrounded} "
            f"not grounded in user prompt or signed execution receipts (grounded values: {sorted(active_ledger.receipt_numbers)[:8]}).",
            primary,
        )

    return None
