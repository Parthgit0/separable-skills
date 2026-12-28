# Can skills be carved out of a small model? (2026-12-28, MacBook Air M1, 8 GB)

Method: run example prompts, score each MLP neuron by how much it contributes (activation x output weight; for MoE also x expert gate), switch off the lowest-scoring ones in every layer. No training. Scores below count only questions the uncut model got right.

## Granite 4.0 H Tiny, 4-bit (only expert neurons cut; shared block, Mamba, attention and router untouched)
| Kept | Picked by | Logic /85 | Sums /60 | GSM8K /54 | Trivia /83 |
|---|---|---|---|---|---|
| 50% | math A / B | 77 / 72 | 60 / 60 | 49 / 48 | 18 / 14 |
| 50% | logic A / B | 81 / 82 | 33 / 17 | 8 / 4 | 27 / 28 |
| 50% | trivia A | 65 | 1 | 0 | 67 |
| 50% | general A | 56 | 1 | 1 | 30 |
| 50% | random x4 | 43-54 | 22-31 | 3-7 | 23-29 |
| 30% | math A / B | 62 / 64 | 60 / 59 | 48 / 47 | 8 / 7 |
| 30% | logic A / B | 81 / 82 | 1 / 0 | 0 / 0 | 14 / 10 |
| 30% | trivia A / B | 47 / 53 | 1 / 1 | 0 / 0 | 54 / 55 |
| 30% | general A / B | 57 / 51 | 0 / 1 | 1 / 1 | 21 / 20 |
| 30% | random x3 | 9-29 | 1-6 | 0 | 11-16 |
| 30% | math+logic | 84 | 60 | 44 | 7 |
| 20% | math+logic | 76 | 59 | 35 | 9 |
| 20% | math | 63 | 57 | 46 | 10 |
| 10% | math | 48 | 53 | 39 | 9 |
| 5% | math | 25 | 50 | 26 | 8 |
| 0% | none | 6 | 1 | 0 | 8 |

All rules in out/PLAN_stage2.md (written before the results) were met.

### Physically smaller math model: models/granite-math-20pct
| | Original | Packed |
|---|---|---|
| File | 3.91 GB | 1.66 GB |
| Peak memory (bench) | 4.6 GB | 2.4 GB |
| Speed, 1 / 6 questions at once | 40 / 57 tok/s | 28 / 50 tok/s |

Packed scores: logic 62, sums 58, GSM8K 46, trivia 10 (switched-off version: 63, 57, 46, 10). GSM8K totals match but 6 of 54 individual verdicts differ, because down-projection weights were re-stored at 8-bit.

## Qwen2.5-1.5B, 8-bit (dense; all MLP neurons eligible)
- 50% kept: broken even with a closed-form refit (0/64 GSM8K).
- First tests at 90/80/70% kept: strong math vs trivia split (70%: math-picked 37/64 and 14/149; trivia-picked 0/64 and 86/149).
- Reworded check at 90% kept, fresh examples: math- and logic-picked looked alike, and one random draw tied them on GSM8K (29/56). Two of three preset rules failed. The 80/70% results were not repeated with new wording.

## Conclusions
1. No sign of one general reasoning core: neurons picked by logic do not keep math. Separate, partly overlapping skills fit better.
2. In Granite, facts, logic puzzles and math can each be kept while the others are lost.
3. Granite tolerates far deeper cuts than Qwen. MoE design is a possible reason, but the models also differ in size, strength and in what was eligible for cutting.

## Limits
- One MoE model. "Math" is school word problems and sums; "logic" is two templated puzzle types with one-word answers.
- Test questions were the same for example sets A and B; 5-20% cuts and math+logic used set A only.
- Granite's step-by-step logic test was dropped for speed; swap-tracking puzzles were dropped because uncut Qwen was at chance.
- Grading errors were found and fixed before any carved result; the first rewording of the Qwen check was replaced after seeing only the uncut model.
- Gaps in the logs: Qwen set B/C example texts and detailed per-run settings were not saved.

## Files
- out/all_results.csv: one row per model x question (question, gold, full output, correct). out/summary.csv: totals.
- out/runs.jsonl: settings, timings, memory, versions, code hashes (Granite). out/masks/: kept neurons. out/moe_scores*.npz, out/scores*.npz: neuron importance.
- Rebuild tables: `.venv/bin/python collect.py`. Rerun Granite follow-ups: `./run_stage2.sh` (skips finished runs).
- Ask the small model: `.venv/bin/python pack.py ask models/granite-math-20pct "question"`
