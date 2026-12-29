#!/bin/zsh
# Part 2. One model at a time (memory). Finished steps are skipped, so it can be restarted.
cd ${0:A:h}; setopt pipefail
A=(); for B in "" B; do m=math${B}_0.3; f=trivia${B}_0.3; r=random0_0.3
A+=(${m}:need,told,ask,note ${f}:note,ans-${m},need ${m}:ans-${m} ${r}:note,ans-${m} ${m}:talk-${m}-${f},use-${f},talk-${m}-${m},talk-${m}-${r},use-${m},use-${r},use-uncut mix${B}_0.3:need union${B}_0.3:need); done
.venv/bin/python -u halves.py $A 2>&1 | grep -v Warn >> out/halves_log.txt || exit 1
.venv/bin/python -u halves_probe.py math_0.3 mathB_0.3 2>&1 | grep -v Warn >> out/halves_log.txt
