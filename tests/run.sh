#!/bin/sh
# All tests, at the same time. About half a minute. Add "engine" to test the simulator too.
cd "$(dirname "$0")" || exit 1
out=$(mktemp -d)
for t in test_core test_scale test_regulator test_wiring test_folding test_regulator_page test_machine_page test_page test_page_2 test_view test_evolution test_assistant; do ( python3 $t.py > "$out/$t" 2>&1; echo $? > "$out/$t.code" ) & done
if [ "$1" = engine ]; then for c in sim evo; do ( cd ../engine/$c && cargo test --release --offline --lib --target-dir ../target-tests-$c > "$out/$c" 2>&1; echo $? > "$out/$c.code" ) & done; fi
wait
bad=0
for f in "$out"/*.code; do t=$(basename "$f" .code); if [ "$(cat "$f")" = 0 ]; then echo "$t: passed ($(grep -c '^ok\|\.\.\. ok' "$out/$t"))"; else bad=1; echo "$t: FAILED"; grep -v '^ok' "$out/$t" | tail -20; fi; done
rm -r "$out"
exit $bad
