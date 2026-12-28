#!/bin/zsh
# Granite follow-ups 1-3. Finished runs are skipped, so this can be restarted.
cd ${0:A:h}
[ -f out/moe_scores_B.npz ] || .venv/bin/python moe.py donorsB 2>&1 | grep -v Warn
for a in mathB:0.3 logicB:0.3 triviaB:0.3 generalB:0.3 math:0.2 math:0.1 math:0.05 math:0.0 math+logic:0.3 math+logic:0.2 mathB:0.5 logicB:0.5 random1:0.3 random2:0.3; do
  .venv/bin/python moe.py $a 2>&1 | grep -v Warn; [ ${pipestatus[1]} -ne 0 ] && echo "FAILED $a"
done
.venv/bin/python collect.py
