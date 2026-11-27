#!/usr/bin/env bash
# Copy a set of Core ML exports and charsets into this package.
# Usage: Scripts/install-models.sh <source-directory> [destination]
set -euo pipefail

src="${1:?usage: install-models.sh <source-directory> [destination]}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dst="${2:-$root/models}"

for model in m1 m2 m3 m5 m6 m7 m8 m9 m11; do
    if [[ ! -d "$src/$model.mlmodelc" ]]; then
        echo "missing $model.mlmodelc in $src" >&2
        exit 1
    fi
done

mkdir -p "$dst"
for model in m1 m2 m3 m5 m6 m7 m8 m9 m11; do
    rm -rf "$dst/$model.mlmodelc"
    cp -R "$src/$model.mlmodelc" "$dst/"
done
cp "$src/m4.txt" "$src/m10.txt" "$src/m12.txt" "$dst/"
echo "models installed in $dst"
