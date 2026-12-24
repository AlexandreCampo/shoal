#!/bin/sh
# One static program for this machine and the clusters, so that a trial gives the same numbers everywhere.
cd "$(dirname "$0")/evo" || exit 1
RUSTFLAGS="-C target-feature=+crt-static -C target-cpu=x86-64-v3" cargo build --release --offline --locked --target x86_64-unknown-linux-gnu --target-dir ../target
