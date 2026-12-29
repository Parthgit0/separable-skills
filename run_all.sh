#!/bin/zsh
# Everything left, in order: part 3, direct facts, part 4, scores. Each stage is retried if it is killed; finished rounds are skipped.
cd ${0:A:h}; setopt pipefail
hv() { local d=$1 log=$2 try; shift 2
  for try in 1 2 3 4 5 6 7 8; do
    HALVES_DIR=$d .venv/bin/python -u halves.py $@ 2>&1 | grep --line-buffered -v Warn >> $log; local c=${pipestatus[1]}
    (( c == 0 )) && return 0; print "RESTART: exit code $c in $d, try $try" >> out/run_all_events.txt; sleep 40
  done; print "GAVE UP in $d" >> out/run_all_events.txt; exit 1 }
P3=("${(@f)$(zsh run_part3.sh list)}"); P4=("${(@f)$(zsh run_brief.sh list)}"); DR=(uncut:direct {trivia,mix,math}{,B}_0.3:direct); u=(${(M)P3:#uncut:ask*}); un=(${(M)P3:#union*:ask*})
if [[ $1 == list ]]; then print -l $P3 -- $u $un -- $DR -- $P4; exit; fi
hv out/books out/part3_log.txt $P3
hv out/halves out/part3_log.txt $u $un
hv out/books out/part3_log.txt $DR; hv out/halves out/part3_log.txt $DR
hv out/books out/part4_log.txt $P4; hv out/halves out/part4_log.txt $P4
.venv/bin/python part3_score.py > out/books/scores_log.txt 2>&1; .venv/bin/python part4_score.py > out/books/scores_brief_log.txt 2>&1; print "ALL DONE" >> out/run_all_events.txt
