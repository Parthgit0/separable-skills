# Can half an AI tell when it needs the other half?  Part 2: choosing a half, and two halves working together
Written 2026-12-29 after part 1. Part 1 result: the phantom signal FAILED as a warning about wrong answers (0.49 and 0.57; confidence 0.73 and 0.68).
Known before writing this: the signal separates questions outside the kept skill from those inside it (0.98-1.00). So part 2 was shaped by part 1, and test 2a is expected to pass. Tests 2b and 2c are unknown.
"Half" is loose: each keeps 30% of the expert neurons, and they overlap.

## 2a. Choosing the right half (saved answers, no new answers)
One math half reads the question only. From its router, work out the missing share under the math, logic and facts cuts; the lowest one answers. No tuning.
Passes if: (1) right half chosen for at least 90% of the 282 questions; (2) questions right beat the best single half and a chooser that takes the most confident of the three answers, 95% range above 0; (3) same with set B.
Caution: the three topics look very different, so a pass shows the router carries this for free, not that it is a hard problem.

## 2b. Does it know it needs a fact? (twin questions)
96 sums that need one capital city plus arithmetic, e.g. "...sends 6 boxes to the capital of Peru...", with prices for four cities. Each has a twin naming the city ("...to Lima...").
The math half's phantom signal, averaged over the question. Passes if: it is higher for the version needing the fact in at least 80% of twins AND separates the two versions unpaired with score at least 0.75, in sets A and B.
Compared with: the confidence of the math half's own answer.

## 2c. Two halves talking in plain text
The facts half reads the question and is asked, with the same wording for every helper, for the one fact needed. Its note is pasted under the question for the math half, which answers.
Scored on questions the uncut model gets right. Alone: math half, facts half. Helper controls: math half's own note, random 30% model's note, uncut model's note.
Same-size rival: one 30% model picked on math and facts together. Larger rival: one model keeping both halves' neurons.
Works if: (1) pair is at least 15 points above the better half alone, 95% range above 0; (2) pair beats math half with its own note and with the random model's note, range above 0; (3) pair is right on at least 80%; (4) all repeat with set B halves.
Two halves are only WORTH it if the pair also does at least as well as the same-size single model; reported either way.
Ranges: 2,000 redraws of the questions. Countries used when picking the set A or B facts neurons are left out where enough others exist; otherwise the overlap is reported.

## Amendment, 2026-12-29, written before any pair of halves had answered anything
Seen so far: only the uncut model's answers and the set A facts half's notes, many of which are not facts ("The group pays 6 dollars in total."). 2c stays as written. Added:
## 2d. Two halves in conversation
The math half reads the question and writes the one question it would look up. The helper sees ONLY that question and answers with a name. The math half then gets the question, its own query and the reply, and solves it.
Helpers: facts half, math half itself, random 30% model. Same rules 1-4 as 2c. 2c and 2d are both reported; a pass in 2d alone is reported as "works as a conversation, not as a one-way note".
Also: a logging bug (number overflow) stopped the first run after one round; that round is repeated so that it is logged.

## Added after seeing set A (and the set B conversation total): fairness check
Set A: conversation 75/90, same-size single model 74/90. The pair gets extra steps the single model does not. So the single model (math+facts, 30%) also asks itself and answers, with the same prompts, sets A and B.
Reading: if it then clearly beats the pair (95% range above 0), asking helps and splitting does not. Not part of any pass/fail rule.

# Part 3, written 2026-12-29 before any of its answers: does asking first help everyone, and does it hold on a new kind of question?
New questions: 96 price-list sums needing the AUTHOR of a famous book instead of a capital city. Same prompts, prices, arithmetic and grading as 2d.
## 3a. New kind of question (books; sets A and B; questions the uncut model gets right, at least 60 needed)
Talking works again if, in both sets: (1) math half asking the facts half beats the better half alone by at least 15 points, 95% range above 0; (2) it beats asking itself and asking the random model, range above 0. The old 80% bar is reported but it depends on how hard the facts are.
Splitting is better than one model only if the pair beats the same-size model that asks itself, range above 0, pooled over sets. Worse if the range is below 0. Otherwise no difference shown.
## 3b. Asking first (all 96 questions, not only those the uncut model gets right, because that choice would hide any gain)
Each model alone vs the same model asking itself first: uncut, same-size (30%), both halves' neurons (49%); capitals and books.
Asking first helps a model if the gain pooled over the two kinds of question (and over sets for cut models) has a 95% range above 0. The uncut model already gets 90/96 on capitals, so little room there.
## Added after seeing the set A book conversation (31/96, only 21 replies right): diagnosis, not part of any rule
Ask the facts halves, the same-size models and the uncut model the fact directly ("Who is the author of X?" / "What is the capital of X?"). Separates "the fact was cut away" from "the question was badly asked".

# Part 4, idea from Parth, 2026-12-29: brief the asker about its helper. Written before any briefed answer; part 3 still running
Why: in the book conversation (set A) the math half often asked for a price. It had never been told that its helper only knows facts, cannot see the problem and cannot calculate.
Change: a briefing goes on top of the asking step only (text: BRIEF in halves.py). Its example is a painter, so it gives away neither capitals nor authors. Everything else as in 2d. Written once, not tuned, although it was designed after reading set A book questions.
Every asker gets the same briefing: math half asking facts half; math half asking itself; same-size single model asking itself; uncut model asking itself. Capitals and books, sets A and B.
Rules (questions the uncut model got right unaided; ranges as before, pooled over sets, capitals and books separately):
1. The briefing helps the pair: briefed pair minus unbriefed pair, range above 0, on books (main) and capitals.
2. The helper still matters: briefed pair beats briefed math half asking itself, range above 0, on both.
3. Splitting beats one model: briefed pair minus briefed single model, range above 0. Below 0 = worse. Otherwise no difference shown.
