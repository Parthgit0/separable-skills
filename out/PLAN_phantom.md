# Can half an AI tell when it needs the other half?  Part 1: the phantom signal
Rules written 2026-12-29, BEFORE any signal was measured. Right/wrong answers of the cut models were already known (stage 1-2).

## The signal
The router was never cut. For each token it still picks 6 of 64 experts per layer and gives each a weight.
Each expert has a fixed "missing share": how much of its usual output (squared strength on the neutral general example set) came from neurons now deleted.
Phantom signal of an answer = router weight x missing share, summed over the 6 experts, averaged over the 40 layers and over the tokens that produced the answer.
It needs one 40 x 64 table, no training, and none of the deleted neurons. Expected direction: higher signal = more likely wrong. The direction may not be flipped afterwards.

## The data
Saved answers of the 30% models, replayed. Main: math, logic, trivia (set A). Repeat: mathB, logicB, triviaB.
Compare a wrong answer with a right one only if both come from the SAME model and the SAME kind of question (order puzzle, colour puzzle, GSM8K, capital, other fact).
Only groups with at least 5 right and 5 wrong count. Score = how often the wrong answer has the higher signal (0.50 = coin flip, 1.00 = perfect). All pairs pooled.
Ranges: 2,000 redraws of the questions, the same question kept together across models.

## Rules
1. It warns:            score at least 0.65, and the 95% range stays above 0.50.
2. The router matters:  beats at least 95 of 100 shuffled tables (missing shares handed to the wrong experts within each layer).
3a. Better than confidence:  scores higher than the model's own confidence (average log-probability of its answer), 95% range of the gap above 0.
3b. Adds to confidence:      equal mix of the two beats confidence alone by at least 0.02, 95% range of the gap above 0.
4. It repeats:          rules 1 and 2 also hold on the set B models.

Verdict:  STRONG = 1, 2, 3a, 4.   USEFUL = 1, 2, 3b, 4.   Anything else = the phantom signal does not work as a warning, and we say so.
If it fails, the two-halves test may still go ahead with plain confidence as the trigger, stated openly.

## Reported but not used for the verdict (exploratory)
- signal at the last question token only (a warning before answering); per layer; per kind of question
- true loss: how much output the deleted neurons would really have added (needs the deleted neurons, so it is a ceiling and not a usable signal)
- topic detection: signal on questions outside the kept skill vs inside it
- other cuts: math 20%, math 5%, general 30%, random 30%

## Checks
Replay must reproduce the saved answers: the model's top token equals the saved token for at least 95% of answer tokens.
Limits known now: one AI model; few right answers in some groups; sets A and B share the same test questions, so the repeat tests new cuts, not new questions.
