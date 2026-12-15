#!/usr/bin/env bash
# Layers put back to the base's (METHODOLOGY.md §4.46): outputs of the dictionary-taught recognizer with some of its blocks
# taken from the base, on the test corpora.
# Usage: BENCH_DATA=<bench data folder> ./queue_swap.sh
# Known answer, checked by hand after the first job: every block and h taken from the base must give the base's outputs
# (files uint32 T, uint32 V, float32 T x V), byte for byte or within 1e-5. From the repository, with Git Bash:
#   MSYS_NO_PATHCONV=1 docker run --rm -v "$BENCH_DATA/precomputed:/out:ro" british-phone-recognizer python -c "
#   import numpy as np, pathlib; a, b = pathlib.Path('/out/logits/k-neutral-cl11-s0@b0-24h/saa'), pathlib.Path('/out/logits/base/saa')
#   pairs = [(f.read_bytes(), (b / f.relative_to(a)).read_bytes()) for f in sorted(a.rglob('*.bin'))]
#   d = [np.abs(np.frombuffer(x[8:], np.float32) - np.frombuffer(y[8:], np.float32)).max(initial=0) if x[:8] == y[:8] else np.inf for x, y in pairs]
#   print(len(d), 'files,', sum(x == y for x, y in pairs), 'byte-identical, largest difference', max(d)); assert d and max(d) <= 1e-5"
set -uo pipefail
cd "$(dirname "$0")"
CORPORA=saa ./run.sh logits.py k-neutral-cl11-s0@b0-24h 2>&1 | grep -E "tensors taken|logits written|Traceback|Error"
for blocks in 25-25h 17-24 9-16 1-8 0-8 17-24h 9-24h 1-16 21-21 22-22 23-23 24-24; do
  CORPORA=saa,l2a,saa-others ./run.sh logits.py "k-neutral-cl11-s0@b$blocks" 2>&1 | grep -E "tensors taken|logits written|Traceback|Error"
done
echo "layers put back done"
