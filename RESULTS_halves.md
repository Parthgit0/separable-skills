# Can half an AI tell when it needs the other half?
2026-12-29. Granite 4.0 H Tiny, 4-bit. "Half" = 30% of expert neurons kept; the math and facts halves together hold 49%. Rules: `out/PLAN_phantom.md`, `out/PLAN_halves.md` (including two dated additions).
Short answer: it can tell WHAT KIND of help it needs, not WHEN its own answer is wrong. Asking a half that kept the facts helps the math half on both kinds of fact tested, but splitting never clearly beat one same-size model. Asking itself first helps the full model and the 49% model; for the 30% model it helped on capitals only (this corrects the earlier reading from capitals alone).

## Part 1: router signal as a warning of wrong answers - FAILS
Score (0.50 = coin flip), same model and same kind of question: set A 0.487 [0.42, 0.55], set B 0.571 [0.50, 0.64]. Model's own confidence: 0.728 and 0.682. The output truly lost scores only 0.503 and 0.590.
Other cuts: math 20% 0.559, math 5% 0.606 (confidence 0.458), general 0.438, random 0.537.

## 2a: router picks the right half - PASSES
282/282 on both sets, from the question alone. Questions right: 86% both sets; best single half 63%, 63%; most confident half 70%, 67%. The topics are very different, so this is an easy choice.

## 2b: does it notice it needs a fact (twin questions) - FAILS its full rule
Higher signal for the version needing the fact: 95/96 twins on both sets (bar 80%). Unpaired score 0.681 and 0.724 (bar 0.75). Confidence: 70%, 78% of twins; 0.656, 0.730 unpaired. The difference is tiny (0.411 vs 0.400) and may partly reflect the words "the capital of".

## 2c and 2d: 90 questions needing a capital city plus arithmetic (uncut model right on all)
| | Set A | Set B |
|---|---|---|
| math half told the city (ceiling) | 87 (97%) | 89 (99%) |
| math half + uncut model's note | 86 (96%) | 87 (97%) |
| **2d conversation: math half asks facts half** | **75 (83%)** | **70 (78%)** |
| conversation with itself / random model | 33 / 32 | 37 / 36 |
| 2c one-way note from facts half | 52 (58%) | 37 (41%) |
| note from itself / random model | 44 / 28 | 36 / 22 |
| math half alone | 38 (42%) | 34 (38%) |
| facts half alone | 0 | 0 |
| one same-size model, math+facts | 74 (82%) | 54 (60%) |
| **same model, asks itself first (added later)** | **81 (90%)** | **68 (76%)** |
| one model with both halves' neurons (49%) | 69 (77%) | 81 (90%) |
2c FAILS. 2d passes every rule on set A and misses the 80% bar on set B (78%), so as written it does NOT pass.
Fairness check, both sets pooled: pair minus plain single model +9 points [1, 19]; pair minus single model that asks itself -2 [-11, 7]; asking itself helps the single model by 12 [4, 20].

## Part 3: a new kind of question (author of a book), 76 questions the uncut model got right
| | Set A | Set B |
|---|---|---|
| math half told the author (ceiling) | 73 (96%) | 75 (99%) |
| **math half asks facts half** | **25 (33%)** | **32 (42%)** |
| asks itself / random model | 10 / 9 | 18 / 17 |
| math half alone / facts half alone | 12 / 0 | 14 / 0 |
| one same-size model: plain / asks itself | 41 / 40 | 39 / 33 |
| 49% model: plain / asks itself | 50 / 62 | 49 / 55 |
3a PASSES (both rules, both sets): +17 points [7, 29] and +24 [11, 37] over the better half. The level is far below the old 80% bar.
Pair minus same-size model that asks itself, pooled: -11 points [-21, +1]: no difference shown, leaning against the pair.

3b, asking itself first, all 96 questions of each kind:
| | Capitals | Books | Pooled gain |
|---|---|---|---|
| uncut | 90 to 92 | 76 to 90 | +8 points [3, 14], helps |
| 49% model (A, B) | 72 to 92, 85 to 89 | 61 to 79, 58 to 68 | +14 [9, 19], helps |
| 30% model (A, B) | 76 to 85, 56 to 71 | 51 to 50, 51 to 45 | +4 [-1, 10], not shown |

Facts asked directly (added later; capitals / books, of 96): uncut 92 / 92; facts half A 85 / 49, B 83 / 56; same-size model A 63 / 44, B 66 / 47; math half A 1 / 0, B 0 / 0.

## Part 4: briefing the asker about its helper (Parth's idea), pooled over sets
| | Books | Capitals |
|---|---|---|
| pair unbriefed (A, B) | 25, 32 of 76 | 75, 70 of 90 |
| pair briefed (A, B) | 26, 36 | 64, 61 |
| 1. briefing helps the pair | +3 points [-7, 13], not shown | -11 [-19, -3], hurts |
| 2. facts half beats asking itself | +20 [11, 28], yes | +34 [26, 42], yes |
| 3. pair beats briefed same-size model | -5 [-15, 4], not shown | -15 [-24, -6], worse |
Uncut model asking itself with the briefing: books 93/96, capitals 92/96. So the briefing can be followed; the math half follows it poorly. The painter example in the briefing was sometimes copied into its questions ("famous picture painted by the author of ..."), a flaw in the wording. The briefing was written after seeing set A book questions and was not tuned.
Right replies from the facts half on books rose from 19, 17 to 21, 26, against 36, 42 when asked directly.

## Limits
One AI model; two kinds of mixed question, both with a price list naming four options, so a guess is right about 1 time in 4; both sets use the same questions; on capitals, 31 (A) and 36 (B) of the 90 countries or cities also appeared in the examples used to pick the facts neurons (conversation: 84% vs 83% seen/unseen in A, 83% vs 74% in B).
2d was added after seeing weak one-way notes and before any pair had answered. The fairness check was added after set A was seen. Asking and answering one's own follow-up question is a known technique (self-ask prompting); only its change with the amount cut might be new, and that has not been checked against the literature. The run was force-killed several times for memory; only complete rounds were kept.

## Files
`phantom.py`, `phantom_score.py` (part 1); `halves_pick.py` (2a); `halves.py`, `halves_probe.py`, `halves_score.py`, `run_halves.sh` (2b-2d); `part3_score.py`, `part4_score.py`, `run_all.sh` (parts 3-4, data in `out/books/` and `out/halves/`). Every question, answer, note and per-token routing record: `out/phantom/`, `out/halves/`; run log `out/runs.jsonl`; masks `out/masks/`.
