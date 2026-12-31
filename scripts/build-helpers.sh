#!/usr/bin/env bash
set -euo pipefail

RATTLE_COMMIT=3237c1496bb7566637d2bacf51c67d8c984d4e56
TOOLCHAIN_URL=https://github.com/orbitingflea/rattle-toolchain/releases/download/rattle-3237c1496-wasm-4e50ba7
COMPILER=rattle-compiler-3237c1496-x86_64-linux.tar.zst
COMPILER_SHA256=e4248ab7a923afc3f33580f912369f1a35b975ba89413018639951cb0d99f968
CHECKED=rattle-checked-3237c1496-x86_64-linux.tar.zst
CHECKED_SHA256=3dddeac7b6a5274433ddf7e79bd86def1d09c1df9415e5579da17a01b29623a9

if [[ $# -ne 1 ]]; then
  echo "usage: $0 INSTALL_DIR" >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$1"
install_dir=$(cd "$1" && pwd)
toolchain=$HOME/.cache/cliproxycli/rattle-$RATTLE_COMMIT
bazel=$(command -v bazelisk || command -v bazel)

if [[ ! -d $toolchain ]]; then
  mkdir -p "$(dirname "$toolchain")"
  staging=$(mktemp -d "$toolchain.XXXXXX")
  trap 'rm -rf "$staging"' EXIT
  git init -q "$staging/source"
  git -C "$staging/source" fetch -q --depth 1 https://github.com/anthropics/rattle.git "$RATTLE_COMMIT"
  git -C "$staging/source" checkout -q FETCH_HEAD
  for asset in "$COMPILER $COMPILER_SHA256" "$CHECKED $CHECKED_SHA256"; do
    read -r name sha256 <<<"$asset"
    curl -fsSL --retry 3 -o "$staging/$name" "$TOOLCHAIN_URL/$name"
    sha256sum --check --quiet <<<"$sha256  $staging/$name"
  done
  tar --zstd -xf "$staging/$COMPILER" -C "$staging/source/rattle" --strip-components=1 rattle-3237c1496/build/rattle
  tar --zstd -xf "$staging/$CHECKED" -C "$staging/source/rattle" build/checked
  mv "$staging/source" "$toolchain"
fi

for name in account-state config-reload reset-claims; do
  (
    cd "$repo/$name"
    "$bazel" test --override_module=rattle="$toolchain/rattle" --define checked=take //...
    install -m 755 bazel-bin/program/program "$install_dir/cliproxycli-$name"
  )
done
