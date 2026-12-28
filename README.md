# Separable Skills Rather Than a Reasoning Core?

Training-free neuron selection in a small dense model (Qwen2.5-1.5B) and a mixture-of-experts model (Granite 4.0 H Tiny), run on a MacBook Air M1 with 8 GB of memory.

**[Read the technical report (PDF)](Technical_Report_Separable_Skills.pdf)** by Dr. Parth Thaker

![Answers retained in Granite after cutting 70% of expert neurons](report/fig_main.png)

*Granite with 70% of its expert neurons cut. Rows: which examples chose the neurons to keep. Columns: answers retained, out of those the full model got right.*

## Findings
- **Skills separate in Granite.** With 70% of expert neurons cut, neurons chosen by math examples keep 88% of GSM8K answers and 9% of trivia. Neurons chosen by logic puzzles keep 96% of logic and no GSM8K. This held with a second, separate set of examples.
- **No sign of one general reasoning core.** Neurons chosen by logic did not preserve math.
- **A smaller math model.** Physically removing 80% of expert neurons cut the file from 3.91 GB to 1.66 GB and kept 46 of 54 GSM8K answers, but generation was about 30% slower for a single question.
- **Much weaker in Qwen.** An apparently strong split mostly faded when test questions were reworded.

These are two models, narrow tasks (school word problems, two-digit sums, two templated puzzle types, simple facts) and small test sets. See the report's limitations section.

## Reproduce
Needs an Apple Silicon Mac. `./setup.sh` installs packages and downloads the datasets and models (about 6 GB).

`out/` already holds the published results, and finished runs are skipped. To rerun from scratch, move `out/` away and create an empty one first.

```bash
P=.venv/bin/python
# Qwen
$P prep.py triv_eval math_eval math_donor && $P check.py
$P cut.py math:0.8 trivia:0.8 general:0.8 random0:0.8        # selector:fraction kept
$P logic.py base && $P logic_donor.py && $P logic.py logic:0.9 math:0.9
$P retest.py base donors logicB:0.9 mathB:0.9 random2:0.9     # reworded check
# Granite
$P moe.py check base donors math:0.5 logic:0.5 trivia:0.5
./run_stage2.sh                                               # second example set, deeper cuts, combined skills
# Smaller model
$P pack.py build out/masks/granite_math_0.2.npz models/granite-math-20pct
$P pack.py ask models/granite-math-20pct "Tom has 3 boxes of 12 pens and gives away 7. How many are left?"
# Tables and figures
$P collect.py && $P report/stats.py && $P report/figs.py
```

## Contents
| Path | What it is |
|---|---|
| `out/all_results.csv` | Every graded answer: 20,610 rows from 79 model runs |
| `out/summary.csv` | Totals per model and test |
| `out/runs.jsonl` | Settings, timings and versions for the Granite runs |
| `out/masks/`, `out/*scores*.npz` | Neurons kept, and neuron importance scores |
| `out/PLAN_stage2.md` | Success criteria written before the follow-up Granite results |
| `report/` | LaTeX source, figures and statistics |

Not included: model weights, the downloaded datasets, and the general-text selection examples (they reproduce Dolly 15k text; `moe.py donors` rebuilds them).

## Credits
Prompted by [Cale Experimentation](https://github.com/ParkingSoman/Cale_Experimentation). Result files include questions from [GSM8K](https://github.com/openai/grade-school-math) and [PopQA](https://huggingface.co/datasets/akariasai/PopQA). An AI coding assistant (Claude Code) was used to implement and run the experiments, analyse the results and draft the report.

## Licence
[MIT](LICENSE). Questions from GSM8K and PopQA that appear in the result files remain under their own terms.
