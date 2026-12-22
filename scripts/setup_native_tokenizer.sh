#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT"

if [ -f "$HOME/.cargo/env" ]; then
    source "$HOME/.cargo/env"
fi

if ! command -v cargo >/dev/null 2>&1; then
    INSTALLER="$(mktemp)"

    trap 'rm -f "$INSTALLER"' EXIT

    curl --proto '=https' --tlsv1.2 -sSf \
        https://sh.rustup.rs \
        -o "$INSTALLER"

    sh "$INSTALLER" -y --profile minimal

    source "$HOME/.cargo/env"
fi

mkdir -p .cache

if [ ! -d .cache/tokenizers-cpp/.git ]; then
    git clone \
        --branch v0.1.1 \
        --recursive \
        https://github.com/mlc-ai/tokenizers-cpp.git \
        .cache/tokenizers-cpp
fi

cd .cache/tokenizers-cpp

if [ "$(git rev-parse HEAD)" != \
     "$(git rev-parse 'v0.1.1^{commit}')" ]; then
    echo "[FAIL] Unexpected tokenizers-cpp revision"
    exit 1
fi

git submodule update --init --recursive

python3 <<'PY'
from pathlib import Path

path = Path("rust/src/lib.rs")

content = path.read_text()

replacements = [
    (
        "BPE::new(vocab, merges)",
        "BPE::new(vocab.into_iter().collect(), merges)"
    ),
    (
        "(*handle).decode_str.len()",
        "(&(*handle).decode_str).len()"
    ),
    (
        "(*handle).id_to_token_result.len()",
        "(&(*handle).id_to_token_result).len()"
    ),
]

for old, new in replacements:
    if old in content:
        content = content.replace(old, new)
    elif new not in content:
        raise RuntimeError(
            f"Expected expression not found: {old}"
        )

path.write_text(content)

cargo = Path("rust/Cargo.toml")

content = cargo.read_text()

old = 'version = "0.21.0"'
new = 'version = "=0.21.4"'

if old in content:
    content = content.replace(old, new)
elif new not in content:
    raise RuntimeError("Unexpected tokenizers dependency")

cargo.write_text(content)

print("[PASS] Tokenizer compatibility patches applied")
PY

rustc --version
cargo --version

echo "========== NATIVE TOKENIZER ENVIRONMENT READY =========="
