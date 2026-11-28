"""M1 tests for opengp_native pybind11 bindings and C++ engine probes."""

from __future__ import annotations

import gc
import struct
from pathlib import Path

from opengp_mesh.common.native import load_opengp_native

from .gguf_fixture import write_tiny_llama_gguf


def test_probe_hardware_and_inspect_model(tmp_path: Path) -> None:
    native = load_opengp_native()

    hw = native.probe_hardware()
    assert hw.backend_name in ("CUDA", "METAL", "VULKAN", "CPU")
    assert hw.cpu_threads >= 1
    assert hw.total_ram_bytes > 0
    assert hw.free_ram_bytes > 0

    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    insp = native.inspect_model(str(gguf_path))
    assert insp.ok, insp.error
    assert insp.model_name == "tiny-test-llama"
    assert insp.arch == "llama"
    assert insp.n_layers == 6
    assert insp.d_model == 64
    assert insp.d_ff == 128
    assert insp.n_heads == 4
    assert insp.n_kv_heads == 2
    assert insp.d_head_k == 16
    assert insp.d_head_v == 16
    assert insp.vocab_size == 260
    assert not insp.tied_embeddings
    assert not insp.has_chat_template
    assert len(insp.layer_weight_bytes) == 6
    assert all(b > 0 for b in insp.layer_weight_bytes)
    assert insp.total_layer_weight_bytes == sum(insp.layer_weight_bytes)
    # 2 kv_heads * 16 dim = 32 elems; K+V F16 = 2 * 64 = 128 B; F32 = 2 * 128 = 256 B
    assert insp.kv_bytes_per_token_per_attn_layer_f16 == 128
    assert insp.kv_bytes_per_token_per_attn_layer_f32 == 256


def test_three_stage_pipeline_bit_exact_and_fp16_roundtrip(tmp_path: Path) -> None:
    native = load_opengp_native()
    gguf_path = str(write_tiny_llama_gguf(tmp_path / "tiny.gguf"))

    perception = native.PerceptionPipeline()
    assert perception.initialize(gguf_path)
    p_out = perception.process("Hello world", "")
    assert p_out.n_tokens >= 2
    assert p_out.d_model == 64

    # Monolithic baseline [0..6)
    mono_opts = native.ReasoningOptions()
    mono_opts.device = native.DevicePreference.CPU
    mono_opts.ctx_size = 128
    mono_opts.verbose = False
    mono = native.ReasoningEngine()
    assert mono.initialize(gguf_path, mono_opts)
    mono_pkt, _ = mono.forward_packet(p_out.to_activation_packet())
    assert mono_pkt.final_norm_applied

    # 3-stage split [0..2), [2..4), [4..6)
    stages = []
    for start, end, is_tail in [(0, 2, False), (2, 4, False), (4, 6, True)]:
        opts = native.ReasoningOptions()
        opts.device = native.DevicePreference.CPU
        opts.ctx_size = 128
        opts.layers.start = start
        opts.layers.end = end
        opts.layers.apply_final_norm = 1 if is_tail else 0
        opts.verbose = False
        eng = native.ReasoningEngine()
        assert eng.initialize(gguf_path, opts)
        stages.append(eng)

    pkt = p_out.to_activation_packet()
    for eng in stages:
        pkt, elapsed_ms = eng.forward_packet(pkt)
        assert elapsed_ms >= 0.0
    assert pkt.final_norm_applied
    assert pkt.next_layer == 6

    mono_floats = struct.unpack(f"<{pkt.n_tokens * pkt.d_model}f", mono_pkt.hidden_states_bytes)
    pipe_floats = struct.unpack(f"<{pkt.n_tokens * pkt.d_model}f", pkt.hidden_states_bytes)
    max_abs_diff = max(abs(a - b) for a, b in zip(mono_floats, pipe_floats))
    assert max_abs_diff == 0.0

    # FP16 activation conversion round-trip
    f16_bytes = pkt.hidden_states_f16_bytes()
    assert len(f16_bytes) == pkt.n_tokens * pkt.d_model * 2
    rebuilt = native.ActivationPacket.from_bytes(
        data=f16_bytes,
        pos_ids=pkt.pos_ids,
        n_tokens=pkt.n_tokens,
        d_model=pkt.d_model,
        next_layer=pkt.next_layer,
        final_norm_applied=pkt.final_norm_applied,
        is_f16=True,
    )
    rebuilt_floats = struct.unpack(f"<{pkt.n_tokens * pkt.d_model}f", rebuilt.hidden_states_bytes)
    f16_err = max(abs(a - b) for a, b in zip(pipe_floats, rebuilt_floats))
    assert f16_err < 1e-2


def test_responding_keep_alive_after_perception_deleted(tmp_path: Path) -> None:
    native = load_opengp_native()
    gguf_path = str(write_tiny_llama_gguf(tmp_path / "tiny.gguf"))

    perception = native.PerceptionPipeline()
    assert perception.initialize(gguf_path)

    r_opts = native.RespondingOptions()
    r_opts.lm_head_device = native.LmHeadDevice.CPU
    r_opts.sampler.temperature = 0.0
    r_opts.sampler.repeat_penalty = 1.0

    responding = native.RespondingEngine()
    assert responding.initialize(gguf_path, perception, r_opts)

    p_out = perception.process("Hello", "")
    recent = list(p_out.token_ids)

    # Drop Python reference to perception; py::keep_alive<1, 3> must keep BpeEngine valid
    del perception
    gc.collect()

    mono_opts = native.ReasoningOptions()
    mono_opts.device = native.DevicePreference.CPU
    mono_opts.ctx_size = 64
    mono_opts.verbose = False
    mono = native.ReasoningEngine()
    assert mono.initialize(gguf_path, mono_opts)
    out_pkt, _ = mono.forward_packet(p_out.to_activation_packet())

    tok = responding.sample_next_bytes(out_pkt.last_token_bytes(), recent)
    assert isinstance(tok, int) and tok >= 0
    text = responding.decode_token(tok) + responding.flush()
    assert isinstance(text, str)
