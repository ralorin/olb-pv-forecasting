#!/bin/bash
# Every experiment of the article, once the inputs are built (see README.md).
# Finished files are skipped, so it can be stopped and started again.
set -euo pipefail
cd "$(dirname "$0")/.."
for e in E1 E2 E2o E3 E4 E5 E6 E7 E8; do
    python -m pvf.run exp "$e"
done
python -m pvf.blend
for e in "E1 E4 E5 E9" E7 E6 E8 E3 E2 "E1 E2o"; do
    # shellcheck disable=SC2086
    python -m pvf.report $e
done
python -m pvf.analysis
python -m pvf.tables
python -m pvf.article
