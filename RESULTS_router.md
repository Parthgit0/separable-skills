# Do cut models loop because the router reaches for deleted neurons?
2026-12-29. Granite 4.0 H Tiny, 4-bit, 30% of expert neurons kept. Rules written first: `out/PLAN_router.md`. All four rules FAIL.
The idea was posted by the author of the thread this project started from. Test: multiply each expert's router probability by the share of its usual output that survived (no training, strength not tuned).

## The correction did change the router (GSM8K answers)
| | reach for missing neurons | output really lost |
|---|---|---|
| logic A / B | 0.53 to 0.19 / 0.52 to 0.19 | 0.59 to 0.36 / 0.59 to 0.36 |
| facts A / B | 0.61 to 0.17 / 0.60 to 0.17 | 0.75 to 0.43 / 0.74 to 0.44 |

## Looping went UP, not down (answers that loop, of 54)
| | normal | corrected | scrambled correction |
|---|---|---|---|
| logic A | 34 | 32 | 13 |
| logic B | 25 | 28 | 15 |
| facts A | 9 | 33 | 9 |
| facts B | 15 | 18 | 9 |
| **all four (216)** | **83** | **111** | **46** |
Corrected minus normal: +13 points [4, 21], mostly from facts A. Corrected minus scrambled: +30 [21, 39].
Extra models: math 0 to 1, random 4 to 3.

## Right answers
Kept skill: -10 points [-15, -5] corrected; -45 [-52, -38] scrambled. Outside the kept skill: -2 [-4, 0] corrected.
Scrambled loops least but also destroys the kept skill, so fewer loops is not the same as a better model.

## Reading
Less reach for deleted neurons did not mean less looping, so this does not support the router explanation in this form. Also, the random cut has the highest reach (0.70) and few loops (4 of 54).
Earlier observation: in both logic models reach rose in all 59 loops, but with no clear rise before the loop began (notes/loops.py, loops2.py), so it may be a result of the looping text.
Untested guess: steering words into the few intact experts makes the model narrower and more repetitive.

## Limits
One AI model; one correction at one strength; loops counted only on GSM8K and only exact repeats up to 30 tokens; the per-expert share comes from a general example set. A router that is retrained, or that also considers fit, could behave differently.
Files: `router_fix.py`, `router_score.py`, `run_router.sh`, `out/router/`.
