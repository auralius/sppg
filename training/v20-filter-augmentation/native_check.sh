#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for p in "$@"; do
  p=$(realpath "$p")
  g++ -std=c++11 -O2 -Wall -Wextra -Werror -DNOODLE2_GRAPH_MAX_NODES=16 -Icpp/lib/Noodle2/src -I"$p" cpp/lib/Noodle2/src/*.cpp cpp/src/test_golden.cpp -o "$p/test_golden"
  "$p/test_golden" | tee "$p/native_test.log"
  rm "$p/test_golden"
done
