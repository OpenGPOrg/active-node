#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

OUT_DIR="${ROOT_DIR}/src/opengp_mesh/proto"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" -m grpc_tools.protoc \
  -I "${ROOT_DIR}/proto" \
  --python_out="${OUT_DIR}" \
  --grpc_python_out="${OUT_DIR}" \
  "${ROOT_DIR}/proto/active_mesh.proto"

# Convert protoc's top-level absolute import into a package-relative import
sed -i 's/^import active_mesh_pb2 as active__mesh__pb2$/from . import active_mesh_pb2 as active__mesh__pb2/' \
  "${OUT_DIR}/active_mesh_pb2_grpc.py"

echo "Compiled proto/active_mesh.proto -> ${OUT_DIR}"
