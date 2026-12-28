# Granite follow-ups: rules written before any stage 2 carved-model result (2026-12-28)
Scores count only questions the uncut model got right: logic 85, sums 60, GSM8K 54, trivia 83.
1. Repeat (30% kept, fresh example set B; plus random1, random2). Holds if ALL are true:
   a. mathB beats logicB, triviaB, generalB and every random draw on GSM8K and on sums
   b. triviaB beats mathB, logicB, generalB and every random draw on trivia
   c. logicB beats mathB, triviaB, generalB and every random draw on logic
   d. logicB keeps under 10% of GSM8K (set A: 0/54), i.e. logic examples do not preserve math
   At 50%: mathB again keeps logic above the four random draws (43-54/85), logicB again loses most GSM8K.
2. Limit (math set A at 20, 10, 5, 0%). "Survives" = at least 80% of GSM8K kept (44/54). 0% = no expert neurons at all.
3. Combine (math+logic, equal weight after scaling each layer). Works if at 30% it keeps at least 80% of GSM8K (44/54) AND 80% of logic (68/85).
4. Remove: pack the smallest surviving size; must match the masked model's answers closely; report real file size, memory and speed.
