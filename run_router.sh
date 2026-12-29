#!/bin/zsh
# Router correction test. Retried if killed for memory; finished steps are skipped.
cd ${0:A:h}; A=(); for m in logic_0.3 trivia_0.3 logicB_0.3 triviaB_0.3; do A+=(${m}:fix ${m}:scram); done; A+=(math_0.3:fix random0_0.3:fix {logic,trivia}{,B}_0.3:replay)
for try in 1 2 3 4 5 6 7 8; do
  .venv/bin/python -u router_fix.py $A 2>&1 | grep --line-buffered -v Warn | tee -a out/router_log.txt; c=${pipestatus[1]}
  (( c == 0 )) && { echo "ALL DONE"; exit 0 }; echo "RESTART: exit code $c, try $try"; sleep 40
done; echo "GAVE UP"; exit 1
