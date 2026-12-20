#!/usr/bin/env bash
# Bien dich ban do an: xelatex 3 luot de on dinh muc luc / tham chieu.
# Tra ma thoat khac 0 neu bat ky luot nao hong.
set -euo pipefail
cd "$(dirname "$0")"
for i in 1 2 3; do
  echo "=== xelatex luot $i/3 ==="
  if ! xelatex -interaction=nonstopmode -halt-on-error main.tex > "build-pass$i.log" 2>&1; then
    echo "LOI o luot $i. 40 dong cuoi cua build-pass$i.log:" >&2
    tail -n 40 "build-pass$i.log" >&2
    exit 1
  fi
done
echo "=== OK: main.pdf ==="
