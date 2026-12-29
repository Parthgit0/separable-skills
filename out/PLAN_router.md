# Does the router's pull toward deleted neurons cause the looping?  Written 2026-12-29 before any corrected-router answer
Idea under test (posted by the author of the thread this project started from): cut models loop because the unchanged router reaches for neurons that are gone.
Already known from saved answers (exploratory): loops on 54 GSM8K questions: logic 34, logicB 25, facts 9, factsB 15, math 0, random 4. The random model reaches most and loops little.
## Change tested
Router score of each expert + log(surviving share), i.e. its probability is multiplied by the share of its usual output that was not deleted (neutral example set; share floored at 0.01). One 40 x 64 table, no training, strength fixed at 1, not tuned.
Three versions: normal router (saved answers); corrected; scrambled (same numbers handed to the wrong experts within each layer, one fixed shuffle).
Models: logic, facts (30%), sets A and B, on the same 282 questions. Extra, not in the rules: corrected math and random models.
Loop = answer hits the length limit and its last 60 tokens repeat with a period of 1-30 tokens (notes/loops.py), GSM8K only.
## Rules (pooled over the four models; 2,000 redraws of the questions; 95% ranges)
1. Fewer loops: at least a third fewer than normal, range of the drop above 0, and fewer in both logic sets.
2. The right table matters: fewer loops than scrambled, range above 0.
3. More right: more correct answers than normal on questions outside the kept skill, range above 0.
4. No harm: correct answers on the kept skill drop by at most 5 points.
1 and 2 = supports the router explanation of looping. All four = a useful fix. 1 without 2 = any disturbance of the router breaks loops, not evidence for the idea. Neither = not supported in this form.
Check first: with strength 0 the new code must give the saved answers again.
