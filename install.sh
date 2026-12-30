#!/usr/bin/env bash
# XVI NavBench Installer (conda-based)
#
# One-line installation:
#   # Local development (server + client + hf CLI; runtime & scenes download from Hugging Face)
#   curl -fsSL https://raw.githubusercontent.com/xvirobotics/xvinavbench/main/install.sh | bash
#
#   # Official remote evaluation (client SDK only, zero dependencies)
#   curl -fsSL https://raw.githubusercontent.com/xvirobotics/xvinavbench/main/install.sh | bash -s -- --client
#
# From a local checkout:
#   bash install.sh
#   bash install.sh --client
set -euo pipefail

# ============================================================================
# Configuration defaults
# ============================================================================
REPO_OWNER="xvirobotics"
REPO_NAME="xvinavbench"
DEFAULT_VERSION="${XVI_VERSION:-0.1.3}"
DEFAULT_SERVER_VERSION="${XVI_SERVER_VERSION:-${XVI_VERSION:-0.1.1}}"
DEFAULT_PYTHON="${XVI_PYTHON_VERSION:-3.11}"
DEFAULT_HOME="${XVI_HOME:-./XVI-Home10}"
MODE="dev"
ENV_NAME=""
HOME_DIR="$DEFAULT_HOME"
VERSION="$DEFAULT_VERSION"
SERVER_VERSION="$DEFAULT_SERVER_VERSION"
PYTHON_VERSION="$DEFAULT_PYTHON"
INSTALL_HF=1
NO_DEPS=0
TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'

info()  { printf "${BLUE}[INFO]${NC} %s\n" "$*" >&2; }
ok()    { printf "${GREEN}[ OK ]${NC} %s\n" "$*" >&2; }
warn()  { printf "${YELLOW}[WARN]${NC} %s\n" "$*" >&2; }
err()   { printf "${RED}[ERR ]${NC} %s\n" "$*" >&2; }

print_usage() {
  cat <<'USAGE'
XVI NavBench Installer

Usage:
  bash install.sh [OPTIONS]
  curl -fsSL https://raw.githubusercontent.com/xvirobotics/xvinavbench/main/install.sh | bash -s -- [OPTIONS]

Modes:
  --dev, --all         Local development mode (default):
                       installs xvinavbench_server, xvinavbench_client, and huggingface_hub (hf CLI).
                       Runtime assets & 10 Home scenes are downloaded from Hugging Face in Step 2.
  --client             Remote evaluation mode:
                       installs xvinavbench_client only (pure Python, zero dependencies).

Options:
  -e, --env <name>     Conda environment name.
                       Defaults: "xvinavbench" (--dev), "xvinavbench-client" (--client).
      --home <dir>     Suggested directory for Step 2 HF download (default: ./XVI-Home10).
  -p, --python <ver>   Python version for the conda env (default: 3.11, requires >=3.10).
  -v, --version <ver>  Client wheel release version (default: 0.1.3).
      --no-hf          Skip installing huggingface_hub (hf CLI) in --dev mode.
      --no-deps        Pass --no-deps when installing xvinavbench_server.
  -h, --help           Show this help and exit.

Environment variables:
  GITHUB_TOKEN / GH_TOKEN   Optional token if downloading from a private repo/release.
  XVI_CONDA_DIR             Install directory if Miniforge3 needs to be bootstrapped (default: $HOME/miniforge3).
  XVI_HOME                  Same as --home.
  XVI_VERSION               Same as --version.
  XVI_PYTHON_VERSION        Same as --python.

Examples:
  curl -fsSL https://raw.githubusercontent.com/xvirobotics/xvinavbench/main/install.sh | bash
  curl -fsSL https://raw.githubusercontent.com/xvirobotics/xvinavbench/main/install.sh | bash -s -- --client
  bash install.sh --dev --env my-xvi --python 3.11
  bash install.sh --client --env xvi-eval
USAGE
}

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
  case "$1" in
    --client)
      MODE="client"
      shift
      ;;
    --dev|--all)
      MODE="dev"
      shift
      ;;
    -e|--env)
      [[ $# -ge 2 ]] || { err "$1 requires an environment name"; exit 1; }
      ENV_NAME="$2"
      shift 2
      ;;
    --env=*)
      ENV_NAME="${1#--env=}"
      shift
      ;;
    --home)
      [[ $# -ge 2 ]] || { err "$1 requires a directory path"; exit 1; }
      HOME_DIR="$2"
      shift 2
      ;;
    --home=*)
      HOME_DIR="${1#--home=}"
      shift
      ;;
    -p|--python)
      [[ $# -ge 2 ]] || { err "$1 requires a Python version"; exit 1; }
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --python=*)
      PYTHON_VERSION="${1#--python=}"
      shift
      ;;
    -v|--version)
      [[ $# -ge 2 ]] || { err "$1 requires a version string"; exit 1; }
      VERSION="$2"
      SERVER_VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#--version=}"
      SERVER_VERSION="${1#--version=}"
      shift
      ;;
    --no-hf)
      INSTALL_HF=0
      shift
      ;;
    --no-deps)
      NO_DEPS=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      err "Unknown option: $1 (run with --help for usage)"
      exit 1
      ;;
  esac
done

if [[ -z "$ENV_NAME" ]]; then
  if [[ "$MODE" == "client" ]]; then
    ENV_NAME="xvinavbench-client"
  else
    ENV_NAME="xvinavbench"
  fi
fi

# Validate Python version >= 3.10
PY_MAJOR="${PYTHON_VERSION%%.*}"
PY_MINOR_RAW="${PYTHON_VERSION#*.}"
PY_MINOR="${PY_MINOR_RAW%%.*}"
if [[ ! "$PY_MAJOR" =~ ^[0-9]+$ || ! "$PY_MINOR" =~ ^[0-9]+$ ]]; then
  err "Invalid Python version: '$PYTHON_VERSION' (expected e.g. 3.10, 3.11, 3.12)"
  exit 1
fi
if (( PY_MAJOR < 3 || (PY_MAJOR == 3 && PY_MINOR < 10) )); then
  err "XVI NavBench requires Python >= 3.10 (got $PYTHON_VERSION)"
  exit 1
fi

CLIENT_WHL_NAME="xvinavbench_client-${VERSION}-py3-none-any.whl"
SERVER_WHL_NAME="xvinavbench_server-${SERVER_VERSION}-py3-none-any.whl"
RELEASE_BASE_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/v${VERSION}"
RELEASE_API_URL="https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/releases/tags/v${VERSION}"
RAW_DIST_URL="https://raw.githubusercontent.com/${REPO_OWNER}/${REPO_NAME}/main/dist"

# ============================================================================
# Temp workspace (cleaned up automatically on exit)
# ============================================================================
TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

# ============================================================================
# Locate conda (or bootstrap Miniforge3 automatically)
# ============================================================================
CONDA_INSTALL_DIR="${XVI_CONDA_DIR:-$HOME/miniforge3}"

find_conda() {
  if command -v conda >/dev/null 2>&1; then
    command -v conda
    return 0
  fi
  local candidate
  for candidate in \
    "$CONDA_INSTALL_DIR/bin/conda" \
    "$HOME/miniforge3/bin/conda" \
    "$HOME/miniconda3/bin/conda" \
    "$HOME/anaconda3/bin/conda" \
    "$HOME/mambaforge/bin/conda" \
    "/opt/conda/bin/conda" \
    "/usr/local/miniconda3/bin/conda" \
    "/usr/local/anaconda3/bin/conda"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

CONDA_BIN="$(find_conda || true)"
if [[ -z "$CONDA_BIN" ]]; then
  if ! command -v curl >/dev/null 2>&1; then
    err "Neither conda nor curl was found. Install curl or Miniforge first."
    exit 1
  fi
  MF_OS="$(uname -s)"
  MF_ARCH="$(uname -m)"
  MF_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-${MF_OS}-${MF_ARCH}.sh"
  MF_SH="$TMPDIR_WORK/Miniforge3.sh"
  info "conda not found — bootstrapping Miniforge3 into ${CONDA_INSTALL_DIR}..."
  curl -fsSL "$MF_URL" -o "$MF_SH"
  MAMBA_ROOT_PREFIX="$CONDA_INSTALL_DIR" bash "$MF_SH" -b -p "$CONDA_INSTALL_DIR"
  rm -f "$MF_SH"
  CONDA_BIN="$CONDA_INSTALL_DIR/bin/conda"
  ok "Installed Miniforge3: $CONDA_BIN"
fi

ok "Found conda: $CONDA_BIN"
info "Mode: $MODE | Env: $ENV_NAME | Python: $PYTHON_VERSION | Version: $VERSION"

if [[ "$MODE" == "dev" && "$(uname -s)" != "Linux" ]]; then
  warn "Local simulation (xvinavbench_server) requires Linux x86_64 with Isaac Sim 5.1.0."
  warn "For remote evaluation on macOS, pass --client."
fi

# ============================================================================
# Create or reuse conda environment
# ============================================================================
env_exists() {
  "$CONDA_BIN" env list | awk '{print $1}' | grep -Fxq "$1"
}

if env_exists "$ENV_NAME"; then
  info "Conda environment '$ENV_NAME' already exists — reusing it."
else
  info "Creating conda environment '$ENV_NAME' (python=$PYTHON_VERSION)..."
  if ! "$CONDA_BIN" create -y -n "$ENV_NAME" "python=${PYTHON_VERSION}" pip; then
    warn "Default conda channels failed; retrying with https://conda.anaconda.org/conda-forge..."
    "$CONDA_BIN" create -y --override-channels -c https://conda.anaconda.org/conda-forge -n "$ENV_NAME" "python=${PYTHON_VERSION}" pip
  fi
  ok "Created conda environment '$ENV_NAME'."
fi

conda_run() {
  "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" "$@"
}

# ============================================================================
# Resolve wheels (local dist/, GitHub Release API, public URL, raw fallback)
# ============================================================================
SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    conda_run python -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"
  fi
}

download_file() {
  local url="$1"
  local dest="$2"
  local accept="${3:-}"
  local -a args=(-fsSL)
  if [[ -n "$TOKEN" ]]; then
    args+=(-H "Authorization: Bearer ${TOKEN}")
  fi
  if [[ -n "$accept" ]]; then
    args+=(-H "Accept: ${accept}")
  fi
  curl "${args[@]}" "$url" -o "$dest"
}

RELEASE_JSON_CACHE=""
ensure_release_json() {
  [[ -n "$RELEASE_JSON_CACHE" && -f "$RELEASE_JSON_CACHE" ]] && return 0
  local tmp_json="$TMPDIR_WORK/release.json"
  if download_file "$RELEASE_API_URL" "$tmp_json" "application/vnd.github+json" 2>/dev/null; then
    RELEASE_JSON_CACHE="$tmp_json"
    return 0
  fi
  rm -f "$tmp_json"
  return 1
}

release_asset_url() {
  local asset_name="$1"
  ensure_release_json || return 1
  conda_run python -c "
import json, sys
data = json.load(open(sys.argv[1], encoding='utf-8'))
for a in data.get('assets', []):
    if a.get('name') == sys.argv[2]:
        print(a['url'])
        sys.exit(0)
sys.exit(1)
" "$RELEASE_JSON_CACHE" "$asset_name" 2>/dev/null
}

verify_checksum() {
  local file_path="$1"
  local sums_path="$2"
  local file_name
  file_name="$(basename "$file_path")"
  [[ -f "$sums_path" ]] || return 0
  local expected
  expected="$(awk -v f="$file_name" '$2 == f || $2 == ("*" f) {print $1; exit}' "$sums_path")"
  [[ -n "$expected" ]] || return 0
  local actual
  actual="$(sha256_file "$file_path")"
  if [[ "$actual" != "$expected" ]]; then
    err "SHA-256 mismatch for $file_name!"
    err "  expected: $expected"
    err "  actual:   $actual"
    exit 1
  fi
  ok "Verified SHA-256 for $file_name"
}

fetch_wheel() {
  local whl_name="$1"
  local dest="$TMPDIR_WORK/$whl_name"

  if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/dist/$whl_name" ]]; then
    info "Using local wheel: $SCRIPT_DIR/dist/$whl_name"
    printf '%s\n' "$SCRIPT_DIR/dist/$whl_name"
    return 0
  fi

  if ! command -v curl >/dev/null 2>&1; then
    err "curl is required to download wheels."
    exit 1
  fi

  local sums_path="$TMPDIR_WORK/SHA256SUMS"
  if [[ ! -f "$sums_path" ]]; then
    local sums_api_url
    sums_api_url="$(release_asset_url "SHA256SUMS" || true)"
    if [[ -n "$sums_api_url" ]]; then
      download_file "$sums_api_url" "$sums_path" "application/octet-stream" 2>/dev/null || rm -f "$sums_path"
    fi
    if [[ ! -f "$sums_path" ]]; then
      download_file "${RELEASE_BASE_URL}/SHA256SUMS" "$sums_path" 2>/dev/null || rm -f "$sums_path"
    fi
  fi

  info "Downloading $whl_name from GitHub Release v${VERSION}..."
  if [[ -z "$TOKEN" ]] && download_file "${RELEASE_BASE_URL}/${whl_name}" "$dest" 2>/dev/null; then
    verify_checksum "$dest" "$sums_path"
    printf '%s\n' "$dest"
    return 0
  fi

  local api_url
  api_url="$(release_asset_url "$whl_name" || true)"
  if [[ -n "$api_url" ]] && download_file "$api_url" "$dest" "application/octet-stream" 2>/dev/null; then
    verify_checksum "$dest" "$sums_path"
    printf '%s\n' "$dest"
    return 0
  fi

  if download_file "${RELEASE_BASE_URL}/${whl_name}" "$dest" 2>/dev/null; then
    verify_checksum "$dest" "$sums_path"
    printf '%s\n' "$dest"
    return 0
  fi

  info "Release asset unavailable; falling back to raw repo download..."
  if download_file "${RAW_DIST_URL}/${whl_name}" "$dest" 2>/dev/null; then
    ok "Downloaded $whl_name from raw repo dist/."
    printf '%s\n' "$dest"
    return 0
  fi

  err "Failed to download ${whl_name}."
  err "If https://github.com/${REPO_OWNER}/${REPO_NAME} is private, export GITHUB_TOKEN (with repo read access) or clone the repo and run: bash install.sh"
  exit 1
}

# ============================================================================
# Install wheels & hf CLI
# ============================================================================
if [[ "$MODE" == "client" ]]; then
  CLIENT_WHL="$(fetch_wheel "$CLIENT_WHL_NAME")"
  info "Installing xvinavbench_client (pure Python, zero dependencies)..."
  conda_run pip install --no-deps --force-reinstall "$CLIENT_WHL"
  ok "Installed $CLIENT_WHL_NAME"

  info "Verifying installation..."
  conda_run python -c "
import importlib.util
import xvinavbench_client as c
assert importlib.util.find_spec('xvi_bench_client') is None, 'legacy xvi_bench_client must not exist'
assert importlib.util.find_spec('xvi_discrete_adapter') is None, 'legacy xvi_discrete_adapter must not exist'
assert c.BenchmarkClient.head_pitch(25)['parameters']['operation'] == 'head_pitch'
assert c.BenchmarkClient.discrete_sequence(['forward', 'left', 'stop'])[-1] == 'STOP'
print(f'Verified xvinavbench_client {c.__version__} (SDK {c.__sdk_version__}) ->', c.BenchmarkClient.turn(15))
"
  ok "Client verification passed."
else
  SERVER_WHL="$(fetch_wheel "$SERVER_WHL_NAME")"
  CLIENT_WHL="$(fetch_wheel "$CLIENT_WHL_NAME")"

  info "Installing xvinavbench_server..."
  if (( NO_DEPS )); then
    conda_run pip install --no-deps --force-reinstall "$SERVER_WHL"
  else
    conda_run pip install --force-reinstall "$SERVER_WHL"
  fi
  ok "Installed $SERVER_WHL_NAME"

  info "Installing xvinavbench_client (pure Python SDK)..."
  conda_run pip install --no-deps --force-reinstall "$CLIENT_WHL"
  ok "Installed $CLIENT_WHL_NAME"

  if (( ! NO_DEPS )); then
    SIM_DEPS_DIR="$(conda_run python -c 'import os, sys; print(os.path.join(sys.prefix, "share", "xvinavbench", "sim_deps"))')"
    info "Installing Isaac Sim runtime deps from PyPI into $SIM_DEPS_DIR..."
    mkdir -p "$SIM_DEPS_DIR"
    conda_run pip install --no-deps --upgrade --target "$SIM_DEPS_DIR" \
      onnxruntime mujoco zstandard PyOpenGL glfw absl-py etils
    ok "Installed simulator deps (onnxruntime, mujoco, zstandard, PyOpenGL, glfw, absl-py, etils)"
  fi

  HF_CLI_CMD="hf"
  if (( INSTALL_HF )); then
    info "Installing huggingface_hub (hf CLI)..."
    conda_run pip install -U huggingface_hub
    if conda_run bash -c 'command -v hf >/dev/null 2>&1'; then
      HF_CLI_CMD="hf"
    elif conda_run bash -c 'command -v huggingface-cli >/dev/null 2>&1'; then
      HF_CLI_CMD="huggingface-cli"
    fi
    ok "Installed huggingface_hub (CLI: $HF_CLI_CMD)"
  fi

  info "Verifying installation..."
  conda_run xvinavbench-server --version
  conda_run python -c "
import importlib.util, os, sys
import xvinavbench_server as s
import xvinavbench_client as c
assert importlib.util.find_spec('xvi_bench_client') is None, 'legacy xvi_bench_client must not exist'
assert importlib.util.find_spec('xvi_discrete_adapter') is None, 'legacy xvi_discrete_adapter must not exist'
assert c.BenchmarkClient.head_pitch(25)['parameters']['operation'] == 'head_pitch'
assert c.BenchmarkClient.discrete_sequence(['forward', 'left', 'stop'])[-1] == 'STOP'
deps_dir = os.path.join(sys.prefix, 'share', 'xvinavbench', 'sim_deps')
if os.path.isdir(deps_dir):
    for mod in ('onnxruntime', 'mujoco', 'zstandard', 'OpenGL', 'glfw', 'absl', 'etils'):
        assert os.path.isdir(os.path.join(deps_dir, mod)), f'missing {mod} in {deps_dir}'
print(f'Verified xvinavbench_server {s.__version__} + xvinavbench_client {c.__version__} (SDK {c.__sdk_version__}) OK')
"
  ok "Development installation verified."
fi

# ============================================================================
# Next steps
# ============================================================================
printf "\n${BOLD}${GREEN}Installation complete!${NC}\n\n"
printf "Next steps:\n"
printf "  1. Activate the environment:\n"
printf "       ${BOLD}conda activate %s${NC}\n\n" "$ENV_NAME"
if [[ "$MODE" == "client" ]]; then
  printf "  2. Request an access token on the Submission page, then connect:\n"
  printf "       export XVI_API_URL=\"https://eval-api.xvinavbench.xvirobotics.com/api/v1\"\n"
  printf "       export XVI_APPLICATION_ID=\"<your_application_id>\"\n"
  printf "       export XVI_ACCESS_TOKEN=\"<your_access_token>\"\n"
else
  printf "  2. Download Home10 scenes and runtime assets from Hugging Face:\n"
  printf "       %s download xvirobotics/xvinavbench_home10 --repo-type dataset --local-dir %s\n\n" "${HF_CLI_CMD:-hf}" "$HOME_DIR"
  printf "  3. Configure Isaac Sim 5.1 & Isaac Lab 2.3.2, accept EULA, and verify:\n"
  printf "       export ISAAC_SIM_PATH=/isaac-sim\n"
  printf "       export ISAACLAB_PATH=/workspace/isaaclab\n"
  printf "       ACCEPT_EULA=Y xvinavbench-server --home %s doctor\n" "$HOME_DIR"
fi
