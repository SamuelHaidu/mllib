#!/usr/bin/env bash
# One command: format check -> release build + tests -> ASan/UBSan build + tests -> a separate
# project that uses the library (vendored and installed).
#   ./check.sh            everything
#   ./check.sh --fix      apply clang-format first
#   ./check.sh test       only the named stages (format build test asan vendor lint)
set -euo pipefail
cd "$(dirname "$0")"

FIX=0
STAGES=()
for a in "$@"; do
    case "$a" in
        --fix) FIX=1 ;;
        format | build | test | asan | vendor | lint) STAGES+=("$a") ;;
        *) echo "unknown argument: $a" >&2; exit 2 ;;
    esac
done
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(format build test asan vendor)

tool() { for t in "$1" "$1-18" "$1-19" "$1-20"; do command -v "$t" && return 0; done; echo "missing $1" >&2; exit 1; }
CXX=$(tool clang++)
FORMAT=$(tool clang-format)
JOBS=$(nproc)
mapfile -t SRC < <(find include src tests examples -name '*.hpp' -o -name '*.cpp' | sort)
stage() { printf '\n\033[1;34m==> %s\033[0m\n' "$1"; }
t0=$SECONDS

for s in "${STAGES[@]}"; do
    case "$s" in
        format)
            stage format
            [[ $FIX -eq 1 ]] && "$FORMAT" -i --style=file "${SRC[@]}"
            "$FORMAT" --dry-run --Werror --style=file "${SRC[@]}"
            ;;
        build)
            stage "build (release)"
            cmake -S . -B build/release -G Ninja -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_BUILD_TYPE=Release >/dev/null
            cmake --build build/release -j "$JOBS"
            ;;
        test)
            stage "test (release)"
            ctest --test-dir build/release --output-on-failure -j "$JOBS"
            ;;
        asan)
            stage "build + test (ASan/UBSan)"
            cmake -S . -B build/asan -G Ninja -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_BUILD_TYPE=Debug \
                -DML_SANITIZE=address,undefined >/dev/null
            cmake --build build/asan -j "$JOBS"
            ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
                ctest --test-dir build/asan --output-on-failure -j "$JOBS" -LE igpu
            ;;
        vendor)
            stage "use from another project (vendored, installed)"
            rm -rf build/vendor
            cmake -S . -B build/vendor/lib -G Ninja -DCMAKE_CXX_COMPILER="$CXX" -DML_BUILD_TESTS=OFF \
                -DML_BUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/vendor/prefix" >/dev/null
            cmake --build build/vendor/lib -j "$JOBS" --target install >/dev/null
            for mode in vendored installed; do
                cmake -S tests/consumer -B "build/vendor/$mode" -G Ninja -DCMAKE_CXX_COMPILER="$CXX" \
                    -DMODE="$mode" -DMLLIB_DIR="$PWD" --no-warn-unused-cli -DCMAKE_PREFIX_PATH="$PWD/build/vendor/prefix" >/dev/null
                cmake --build "build/vendor/$mode" -j "$JOBS" >/dev/null
                printf '%s: ' "$mode"
                (cd / && "$OLDPWD/build/vendor/$mode/app")
            done
            ;;
        lint)
            stage lint
            TIDY=$(tool clang-tidy)
            "$TIDY" -p build/release --quiet $(printf '%s\n' "${SRC[@]}" | grep '\.cpp$')
            ;;
    esac
done
printf '\n\033[1;32mAll stages passed (%s) in %ss\033[0m\n' "${STAGES[*]}" $((SECONDS - t0))
