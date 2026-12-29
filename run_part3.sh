#!/bin/zsh
# Part 3. One model at a time. Finished steps are skipped, so it can be restarted.
cd ${0:A:h}; setopt pipefail; go() { HALVES_DIR=$1 .venv/bin/python -u halves.py ${@:2} 2>&1 | grep --line-buffered -v Warn >> out/part3_log.txt }
self() { print -- "${1}:ask,ans-${1},talk-${1}-${1}" }
A=(uncut:need); for B in "" B; do m=math${B}_0.3; f=trivia${B}_0.3; r=random0_0.3
A+=(${m}:need,told,ask,ans-${m} ${f}:ans-${m} ${r}:ans-${m} ${m}:talk-${m}-${f},talk-${m}-${m},talk-${m}-${r} mix${B}_0.3:need $(self mix${B}_0.3) ${f}:need union${B}_0.3:need $(self union${B}_0.3)); done
if [[ $1 == list ]]; then print -l $A $(self uncut); exit; fi
go out/books $A $(self uncut) || exit 1
go out/halves $(self uncut) $(self union_0.3) $(self unionB_0.3)
