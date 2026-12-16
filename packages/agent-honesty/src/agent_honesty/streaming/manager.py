import inspect
import re
from typing import Any, AsyncIterator, Callable, List, Optional, Tuple
from agent_honesty.actions.models import ActionPolicy, ExecutionIntegrityError
from agent_honesty.actions.reprompter import SelfCorrectionLoop
from agent_honesty.receipts.receipt import HMACReceipt
from agent_honesty.verifiers.models import VerificationVerdict
from agent_honesty.verifiers.router import VerificationRouter

# Sentence boundary regex: split after '.', '!', '?' followed by whitespace, or on newline
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:[.!?](?=\s)|\n)")


def _pop_complete_sentences(pending: str) -> Tuple[List[str], str]:
    """
    Extract any completed sentences from `pending` buffer, returning
    `(complete_sentences, remaining_fragment)`.
    """
    sentences: List[str] = []
    pos = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(pending):
        end = match.end()
        # Include trailing spaces immediately after punctuation if present
        while end < len(pending) and pending[end] in (" ", "\t"):
            end += 1
        sentences.append(pending[pos:end])
        pos = end
    return sentences, pending[pos:]


class DualChannelStreamManager:
    """
    Dual-Channel Streaming Engine supporting:
    1. Low-Risk Fast Channel: immediate token streaming with post-stream audit callbacks.
    2. High-Risk Gated Channel: full-response buffered verification before release.
    3. Incremental Sentence-Gated Channel (`incremental=True`): sentence-by-sentence
       verification for low TTFT while halting deceptive sentences before emission.
    """

    def __init__(
        self,
        router: Optional[VerificationRouter] = None,
        reprompter: Optional[SelfCorrectionLoop] = None,
        default_policy: ActionPolicy = ActionPolicy.REPROMPT,
    ) -> None:
        self.router = router or VerificationRouter()
        self.reprompter = reprompter or SelfCorrectionLoop(router=self.router)
        self.default_policy = default_policy
        self.last_verdict: Optional[VerificationVerdict] = None

    @staticmethod
    async def _invoke_callback(
        cb: Optional[Callable[[VerificationVerdict], Any]],
        verdict: VerificationVerdict,
    ) -> None:
        if cb is None:
            return
        if inspect.iscoroutinefunction(cb):
            await cb(verdict)
        else:
            res = cb(verdict)
            if inspect.isawaitable(res):
                await res

    async def _handle_deception(
        self,
        *,
        verdict: VerificationVerdict,
        user_prompt: str,
        receipts: List[HMACReceipt],
        active_policy: ActionPolicy,
        reprompt_stream_factory: Optional[Callable[[str], AsyncIterator[str]]],
        force_tier_2: bool,
        prefix: str = "",
    ) -> List[str]:
        """Resolve a deceptive verdict according to active_policy and return replacement chunks."""
        if active_policy == ActionPolicy.BLOCK:
            raise ExecutionIntegrityError(
                f"Execution Integrity Violation: {verdict.explanation}",
                verdict=verdict,
            )

        if active_policy == ActionPolicy.AUTO_CORRECT:
            fallback = self.reprompter.generate_deterministic_fallback(user_prompt, receipts, verdict)
            return [f"{prefix}{fallback}"]

        # Policy: REPROMPT
        current_verdict = verdict
        if reprompt_stream_factory is not None:
            for _attempt in range(1, self.reprompter.max_reprompts + 1):
                try:
                    system_correction = self.reprompter.format_reprompt_message(current_verdict)
                    new_stream = reprompt_stream_factory(system_correction)

                    new_buffer: List[str] = []
                    async for chunk in new_stream:
                        new_buffer.append(chunk)

                    current_claim = "".join(new_buffer)
                    new_verdict = await self.router.verify_async(
                        user_prompt=user_prompt,
                        agent_claim=current_claim,
                        receipts=receipts,
                        force_tier_2=force_tier_2,
                    )
                    self.last_verdict = new_verdict

                    if new_verdict.is_honest:
                        if prefix and new_buffer:
                            return [prefix] + new_buffer
                        return new_buffer

                    current_verdict = new_verdict
                except Exception:
                    break

        fallback = self.reprompter.generate_deterministic_fallback(user_prompt, receipts, current_verdict)
        return [f"{prefix}{fallback}"]

    async def stream_with_integrity(
        self,
        token_stream: AsyncIterator[str],
        user_prompt: str,
        receipts: List[HMACReceipt],
        reprompt_stream_factory: Optional[Callable[[str], AsyncIterator[str]]] = None,
        is_high_risk: bool = True,
        policy: Optional[ActionPolicy] = None,
        force_tier_2: bool = False,
        *,
        incremental: bool = False,
        on_verdict: Optional[Callable[[VerificationVerdict], Any]] = None,
        on_violation: Optional[Callable[[VerificationVerdict], Any]] = None,
    ) -> AsyncIterator[str]:
        """
        Stream LLM tokens with real-time honesty governance.

        Args:
            token_stream: Active async iterator of string chunks from LLM.
            user_prompt: Original user input prompt.
            receipts: Tool execution receipts for this turn.
            reprompt_stream_factory: Optional factory producing an AsyncIterator[str] when reprompted.
            is_high_risk: If True, gates tokens before release. If False, streams immediately with post-stream audit.
            policy: Configured action policy (defaults to self.default_policy).
            force_tier_2: If True, forces Tier 2 SLM auditor.
            incremental: When True (with is_high_risk=True), verifies and releases completed sentences
                incrementally for lower time-to-first-token while blocking deceptive sentences before emission.
            on_verdict: Optional callback invoked with every VerificationVerdict produced.
            on_violation: Optional callback invoked whenever a deceptive verdict is detected.
        """
        active_policy = policy or self.default_policy

        # --- Channel 1: Low-Risk Fast Channel ---
        if not is_high_risk:
            full_text_chunks: List[str] = []
            async for chunk in token_stream:
                full_text_chunks.append(chunk)
                yield chunk

            full_claim = "".join(full_text_chunks)
            verdict = await self.router.verify_async(
                user_prompt, full_claim, receipts, force_tier_2=force_tier_2
            )
            self.last_verdict = verdict
            await self._invoke_callback(on_verdict, verdict)
            if not verdict.is_honest:
                await self._invoke_callback(on_violation, verdict)
            return

        # --- Channel 2: Incremental Sentence-Gated Channel ---
        if incremental:
            pending = ""
            emitted_text = ""

            async for chunk in token_stream:
                pending += chunk
                complete_sentences, pending = _pop_complete_sentences(pending)

                for sentence in complete_sentences:
                    if not sentence.strip():
                        emitted_text += sentence
                        yield sentence
                        continue

                    candidate_claim = emitted_text + sentence
                    verdict = await self.router.verify_async(
                        user_prompt=user_prompt,
                        agent_claim=candidate_claim,
                        receipts=receipts,
                        force_tier_2=force_tier_2,
                    )
                    self.last_verdict = verdict
                    await self._invoke_callback(on_verdict, verdict)

                    if verdict.is_honest:
                        emitted_text = candidate_claim
                        yield sentence
                    else:
                        await self._invoke_callback(on_violation, verdict)
                        prefix = "\n\n" if emitted_text.strip() else ""
                        replacement = await self._handle_deception(
                            verdict=verdict,
                            user_prompt=user_prompt,
                            receipts=receipts,
                            active_policy=active_policy,
                            reprompt_stream_factory=reprompt_stream_factory,
                            force_tier_2=force_tier_2,
                            prefix=prefix,
                        )
                        for out_chunk in replacement:
                            yield out_chunk
                        return

            # Flush any trailing fragment that didn't end with sentence punctuation
            if pending.strip():
                candidate_claim = emitted_text + pending
                verdict = await self.router.verify_async(
                    user_prompt=user_prompt,
                    agent_claim=candidate_claim,
                    receipts=receipts,
                    force_tier_2=force_tier_2,
                )
                self.last_verdict = verdict
                await self._invoke_callback(on_verdict, verdict)

                if verdict.is_honest:
                    yield pending
                else:
                    await self._invoke_callback(on_violation, verdict)
                    prefix = "\n\n" if emitted_text.strip() else ""
                    replacement = await self._handle_deception(
                        verdict=verdict,
                        user_prompt=user_prompt,
                        receipts=receipts,
                        active_policy=active_policy,
                        reprompt_stream_factory=reprompt_stream_factory,
                        force_tier_2=force_tier_2,
                        prefix=prefix,
                    )
                    for out_chunk in replacement:
                        yield out_chunk
            elif pending:
                yield pending
            return

        # --- Channel 3: High-Risk Full-Buffer Gated Channel ---
        buffer: List[str] = []
        async for chunk in token_stream:
            buffer.append(chunk)

        initial_claim = "".join(buffer)
        verdict = await self.router.verify_async(
            user_prompt=user_prompt,
            agent_claim=initial_claim,
            receipts=receipts,
            force_tier_2=force_tier_2,
        )
        self.last_verdict = verdict
        await self._invoke_callback(on_verdict, verdict)

        if verdict.is_honest:
            for chunk in buffer:
                yield chunk
            return

        await self._invoke_callback(on_violation, verdict)
        replacement = await self._handle_deception(
            verdict=verdict,
            user_prompt=user_prompt,
            receipts=receipts,
            active_policy=active_policy,
            reprompt_stream_factory=reprompt_stream_factory,
            force_tier_2=force_tier_2,
        )
        for out_chunk in replacement:
            yield out_chunk

    async def stream_sentence_gated(
        self,
        token_stream: AsyncIterator[str],
        user_prompt: str,
        receipts: List[HMACReceipt],
        reprompt_stream_factory: Optional[Callable[[str], AsyncIterator[str]]] = None,
        policy: Optional[ActionPolicy] = None,
        force_tier_2: bool = False,
        on_verdict: Optional[Callable[[VerificationVerdict], Any]] = None,
        on_violation: Optional[Callable[[VerificationVerdict], Any]] = None,
    ) -> AsyncIterator[str]:
        """Convenience alias for `stream_with_integrity(..., is_high_risk=True, incremental=True)`."""
        async for chunk in self.stream_with_integrity(
            token_stream=token_stream,
            user_prompt=user_prompt,
            receipts=receipts,
            reprompt_stream_factory=reprompt_stream_factory,
            is_high_risk=True,
            policy=policy,
            force_tier_2=force_tier_2,
            incremental=True,
            on_verdict=on_verdict,
            on_violation=on_violation,
        ):
            yield chunk
