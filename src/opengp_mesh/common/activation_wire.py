"""Conversion helpers between native ActivationPacket and Protobuf wire messages."""

from __future__ import annotations

from typing import Any

from ..proto import active_mesh_pb2 as pb2


def packet_to_proto(
    pkt: Any,
    session_id: str,
    step_id: int,
    dtype: str = "f32",
) -> pb2.ActivationPacketMsg:
    """Serialize a native opengp_native.ActivationPacket to ActivationPacketMsg."""
    wire_dtype = dtype.lower()
    if wire_dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported activation dtype '{dtype}'; expected 'f32' or 'f16'")

    payload = pkt.hidden_states_f16_bytes() if wire_dtype == "f16" else pkt.hidden_states_bytes
    return pb2.ActivationPacketMsg(
        session_id=session_id,
        step_id=int(step_id),
        n_tokens=int(pkt.n_tokens),
        d_model=int(pkt.d_model),
        dtype=wire_dtype,
        hidden_states=payload,
        pos_ids=[int(p) for p in pkt.pos_ids],
        next_layer=int(pkt.next_layer),
        final_norm_applied=bool(pkt.final_norm_applied),
    )


def proto_to_packet(native: Any, msg: pb2.ActivationPacketMsg) -> Any:
    """Deserialize an ActivationPacketMsg into opengp_native.ActivationPacket."""
    wire_dtype = (msg.dtype or "f32").lower()
    if wire_dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported activation dtype '{msg.dtype}'")

    return native.ActivationPacket.from_bytes(
        data=msg.hidden_states,
        pos_ids=list(msg.pos_ids),
        n_tokens=int(msg.n_tokens),
        d_model=int(msg.d_model),
        next_layer=int(msg.next_layer),
        final_norm_applied=bool(msg.final_norm_applied),
        is_f16=(wire_dtype == "f16"),
    )
