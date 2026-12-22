#!/usr/bin/env sh
set -eu

REPO="amanuel-axion/axion"
INSTALL_DIR="${HOME}/.local/bin"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
  Linux:x86_64)
    ASSET="axion-x86_64-unknown-linux-gnu.tar.gz"
    ;;
  Darwin:arm64)
    ASSET="axion-aarch64-apple-darwin.tar.gz"
    ;;
  Darwin:x86_64)
    ASSET="axion-x86_64-apple-darwin.tar.gz"
    ;;
  *)
    echo "Unsupported platform: ${OS}${ARCH}" >&2
    echo "Build from source with: cargo install --git https://github.com/${REPO}.git axion-cli" >&2
    exit 1
    ;;
esac

URL="https://github.com/${REPO}/releases/latest/download/${ASSET}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$INSTALL_DIR"
echo "Downloading ${URL} ..."
curl -fsSL "$URL" -o "${TMP_DIR}/${ASSET}"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$INSTALL_DIR"
chmod +x "${INSTALL_DIR}/axion"

echo "Installed axion to ${INSTALL_DIR}/axion"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Add this to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
    ;;
esac
echo "Run: axion doctor"
