"""Shared Gateway (Perception + RespondingEngine + autoregressive decode loop).

Identical code runs on either the Central Server (--gateway-mode server) or
Active Worker 0 (--gateway-mode worker).
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .models import PromptResult, SamplingParams, StageTelemetry
from .native import load_opengp_native

ForwardFn = Callable[[Any, int], Tuple[bytes, List[StageTelemetry]]]
RecoverFn = Callable[[int, Any, List[int], Exception], Tuple[bytes, List[StageTelemetry]]]
TokenCallback = Callable[[int, str], None]


def _resolve_lm_head_device(native: Any, device: str) -> Any:
    key = device.strip().lower()
    if key == "cpu":
        return native.LmHeadDevice.CPU
    if key == "gpu":
        return native.LmHeadDevice.GPU
    if key == "auto":
        return native.LmHeadDevice.AUTO
    raise ValueError(f"Invalid lm_head_device '{device}'; expected 'cpu', 'auto', or 'gpu'")


class Gateway:
    """Hosts Phase 1 Perception + Phase 3 Responding and drives the sequential decode loop."""

    def __init__(self) -> None:
        self._native = load_opengp_native()
        self._perception = None
        self._responding = None
        self._model_path: str = ""

    @property
    def is_initialized(self) -> bool:
        return self._perception is not None and self._responding is not None

    @property
    def lm_head_backend_name(self) -> str:
        if self._responding is None:
            return ""
        return str(self._responding.backend_name)

    def initialize(
        self,
        model_path: str,
        lm_head_device: str = "cpu",
        gpu_device_id: int = -1,
        n_threads: int = 0,
    ) -> None:
        perception = self._native.PerceptionPipeline()
        if not perception.initialize(model_path):
            raise RuntimeError(f"PerceptionPipeline::initialize failed for '{model_path}'")

        r_opts = self._native.RespondingOptions()
        r_opts.lm_head_device = _resolve_lm_head_device(self._native, lm_head_device)
        r_opts.gpu_device_id = int(gpu_device_id)
        r_opts.n_threads = int(n_threads)

        responding = self._native.RespondingEngine()
        if not responding.initialize(model_path, perception, r_opts):
            raise RuntimeError(f"RespondingEngine::initialize failed for '{model_path}'")

        self._perception = perception
        self._responding = responding
        self._model_path = model_path

    def reset(self) -> None:
        if self._responding is not None:
            self._responding.reset()

    def close(self) -> None:
        self._responding = None
        self._perception = None
        self._model_path = ""

    def build_h0_packet(self, token_ids: Sequence[int]) -> Any:
        """Re-embed an explicit sequence of token IDs into a batched H_0 ActivationPacket."""
        if not self.is_initialized:
            raise RuntimeError("Gateway is not initialized")
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("token_ids cannot be empty for build_h0_packet")
        chunks = [self._perception.embed_token_bytes(tid) for tid in tokens]
        return self._native.ActivationPacket.from_bytes(
            data=b"".join(chunks),
            pos_ids=list(range(len(tokens))),
            n_tokens=len(tokens),
            d_model=int(self._perception.d_model),
            next_layer=0,
            final_norm_applied=False,
            is_f16=False,
        )

    def run_prompt(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 256,
        effective_ctx_size: int = 512,
        sampling: Optional[SamplingParams] = None,
        forward_fn: Optional[ForwardFn] = None,
        on_token: Optional[TokenCallback] = None,
        recover_fn: Optional[RecoverFn] = None,
        resume_generated_token_ids: Optional[Sequence[int]] = None,
        resume_h_last: Optional[bytes] = None,
        on_prompt_tokens: Optional[Callable[[int], None]] = None,
    ) -> PromptResult:
        if not self.is_initialized:
            raise RuntimeError("Gateway is not initialized")
        if forward_fn is None:
            raise ValueError("forward_fn must be provided")

        params = sampling or SamplingParams()
        self._responding.configure_sampler(params.to_native(self._native))
        self._responding.reset()

        p_out = self._perception.process(prompt, system_prompt)
        if p_out.n_tokens == 0:
            raise RuntimeError("Perception produced 0 tokens for prompt")
        if p_out.n_tokens > effective_ctx_size:
            raise RuntimeError(
                f"Prompt length ({p_out.n_tokens} tokens) exceeds effective_ctx_size ({effective_ctx_size})"
            )
        if on_prompt_tokens is not None:
            on_prompt_tokens(int(p_out.n_tokens))

        def _call_forward(
            pkt: Any,
            step_id: int,
            target_tokens: Sequence[int],
        ) -> Tuple[bytes, List[StageTelemetry]]:
            try:
                return forward_fn(pkt, step_id)
            except Exception as exc:
                if recover_fn is None:
                    raise
                return recover_fn(step_id, pkt, [int(t) for t in target_tokens], exc)

        t_prefill_start = time.perf_counter()
        prompt_tokens_list = [int(t) for t in p_out.token_ids]
        prefill_telemetry: List[StageTelemetry] = []
        last_decode_telemetry: List[StageTelemetry] = []

        if resume_generated_token_ids:
            resumed = [int(t) for t in resume_generated_token_ids]
            # Silently replay UTF-8 detokenizer buffer so partial multi-byte chars stay aligned
            for tid in resumed:
                self._responding.decode_token(tid)
            recent_tokens = prompt_tokens_list + resumed
            generated_token_ids = list(resumed)
            n_past = len(recent_tokens)
            step = len(generated_token_ids)

            if resume_h_last:
                h_last_bytes = bytes(resume_h_last)
            else:
                if n_past > effective_ctx_size:
                    raise RuntimeError(
                        f"Resumed token count ({n_past}) exceeds effective_ctx_size ({effective_ctx_size})"
                    )
                full_h0 = self.build_h0_packet(recent_tokens)
                h_last_bytes, prefill_telemetry = _call_forward(full_h0, step, recent_tokens)
        else:
            recent_tokens = list(prompt_tokens_list)
            generated_token_ids = []
            n_past = int(p_out.n_tokens)
            step = 0
            h_last_bytes, prefill_telemetry = _call_forward(
                p_out.to_activation_packet(),
                0,
                recent_tokens,
            )

        prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0

        t_decode_start = time.perf_counter()
        pieces: List[str] = []
        stop_reason = "max_tokens"

        while max_tokens == 0 or step < max_tokens:
            next_id = int(self._responding.sample_next_bytes(h_last_bytes, recent_tokens))
            if self._responding.is_stop_token(next_id):
                stop_reason = "EOT"
                break

            piece = self._responding.decode_token(next_id)
            pieces.append(piece)
            if on_token is not None:
                on_token(next_id, piece)

            recent_tokens.append(next_id)
            generated_token_ids.append(next_id)

            if max_tokens > 0 and len(generated_token_ids) >= max_tokens:
                stop_reason = "max_tokens"
                break
            if n_past >= effective_ctx_size:
                stop_reason = "ctx_limit"
                break

            step_pkt = self._perception.embed_token_packet(next_id, n_past)
            h_last_bytes, last_decode_telemetry = _call_forward(step_pkt, step + 1, recent_tokens)
            n_past += 1
            step += 1

        tail = self._responding.flush()
        if tail:
            pieces.append(tail)
            if on_token is not None:
                on_token(-1, tail)

        decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

        return PromptResult(
            prompt=prompt,
            response_text="".join(pieces),
            generated_token_ids=generated_token_ids,
            stop_reason=stop_reason,
            prompt_tokens=int(p_out.n_tokens),
            generated_tokens=len(generated_token_ids),
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            prefill_telemetry=prefill_telemetry,
            last_decode_telemetry=last_decode_telemetry,
        )
