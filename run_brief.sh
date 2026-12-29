#!/bin/zsh
# Part 4: the asker is briefed about its helper. run_brief.sh list | run_brief.sh
cd ${0:A:h}; self() { print -- "${1}:bask,bans-${1},btalk-${1}-${1}" }; A=()
for B in "" B; do m=math${B}_0.3; f=trivia${B}_0.3; A+=(${m}:bask,bans-${m} ${f}:bans-${m} ${m}:btalk-${m}-${f},btalk-${m}-${m} $(self mix${B}_0.3)); done; A+=($(self uncut))
if [[ $1 == list ]]; then print -l $A; exit; fi
for d in out/books out/halves; do HALVES_DIR=$d caffeinate -i .venv/bin/python -u halves.py $A 2>&1 | grep --line-buffered -v Warn >> out/part4_log.txt; done
