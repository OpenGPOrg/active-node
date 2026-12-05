"""Shared configuration constants for OpenGP active compute mesh."""

GRPC_MAX_MESSAGE_LENGTH = 64 * 1024 * 1024  # 64 MiB

GRPC_SERVER_OPTIONS = [
    ("grpc.max_send_message_length", GRPC_MAX_MESSAGE_LENGTH),
    ("grpc.max_receive_message_length", GRPC_MAX_MESSAGE_LENGTH),
    ("grpc.keepalive_time_ms", 30000),
    ("grpc.keepalive_timeout_ms", 10000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.min_ping_interval_without_data_ms", 15000),
    ("grpc.http2.max_pings_without_data", 0),
]

GRPC_CHANNEL_OPTIONS = [
    ("grpc.max_send_message_length", GRPC_MAX_MESSAGE_LENGTH),
    ("grpc.max_receive_message_length", GRPC_MAX_MESSAGE_LENGTH),
    ("grpc.use_local_subchannel_pool", 1),
    ("grpc.initial_reconnect_backoff_ms", 500),
    ("grpc.min_reconnect_backoff_ms", 5000),
    ("grpc.max_reconnect_backoff_ms", 10000),
    ("grpc.keepalive_time_ms", 30000),
    ("grpc.keepalive_timeout_ms", 10000),
    ("grpc.keepalive_permit_without_calls", 1),
]

VALID_TRANSPORTS = ("grpc", "p2p")
DEFAULT_TRANSPORT = "grpc"
P2P_ACTIVE_PROTOCOL = "/opengp/active/1.0.0"

DEFAULT_SERVER_PORT = 50050
DEFAULT_WORKER_PORT = 50051

DEFAULT_SERVER_P2P_PORT = 4001
DEFAULT_WORKER_P2P_PORT = 0
P2P_MAX_FRAME_BYTES = GRPC_MAX_MESSAGE_LENGTH

DEFAULT_RELAY_MAX_DURATION_SEC = 3600
DEFAULT_RELAY_MAX_CIRCUIT_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_RELAY_MAX_CIRCUIT_CONNS = 256
DEFAULT_RELAY_MAX_RESERVATIONS = 128
DEFAULT_RELAY_RESERVATION_TTL_SEC = 3600

DEFAULT_HEARTBEAT_INTERVAL_SEC = 5.0
DEFAULT_WORKER_STALE_TIMEOUT_SEC = 20.0

INSPECT_TIMEOUT_SEC = 30.0
ASSIGN_TIMEOUT_SEC = 180.0
FORWARD_TIMEOUT_SEC = 120.0
RESET_TIMEOUT_SEC = 30.0
RUN_PROMPT_TIMEOUT_SEC = 600.0
REGISTER_TIMEOUT_SEC = 10.0
HEARTBEAT_TIMEOUT_SEC = 5.0
STATE_TIMEOUT_SEC = 10.0
FLUSH_TIMEOUT_SEC = 30.0
RESTORE_TIMEOUT_SEC = 180.0

DEFAULT_FAILOVER_WAIT_SEC = 5.0
DEFAULT_RS_K = 4
DEFAULT_RS_M = 2
DEFAULT_CHECKPOINT_INTERVAL = 16
DEFAULT_CHECKPOINT_DTYPE = "f32"
