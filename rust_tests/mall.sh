#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
for app in ato e fileops mysort real tap td tphi ttt tmm; do
    for opt in 0 1 2 3; do
        bash "$script_dir/m.sh" "$app" "$opt"
    done
done
