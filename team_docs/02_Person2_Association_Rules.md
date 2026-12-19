# Person 2 — Association Rules Owner (Apriori & FP-Growth)

**Your mission:** Show that the patterns inside students' course histories can be mined automatically —
and that Apriori and FP-Growth find *the same* patterns at different computational cost.

**You own:** `mine_rules()` + `RuleRecommender` in `recsys.py` · Notebook §3 · Report section: *Association Rule Mining* ·
Graphs: runtime comparison + top-rules table.

---

## 1. Theory you must understand

### Transactions and baskets
Market-basket analysis treats each **student as a transaction** and their completed courses as **items**.
Our basket (`profile_items()` in `recsys.py`) contains:
- completed course codes, e.g. `832960975`, `832945527`;
- `INT:<track>` tags for each declared/derived interest, e.g. `INT:Machine Learning`;
- `STRONG:<track>` tags when the student completed ≥2 courses in a track (binary data: the
  synthetic version's "average ≥ 80" becomes "≥2 completed", since every grade is the 100 sentinel).

### The three measures (memorize formulas)
For a rule `A → C` over N students:
- **support(A∪C)** = (# students whose basket contains A∪C) / N — *how frequent is the pattern?*
- **confidence(A→C)** = support(A∪C) / support(A) = P(C | A) — *when A happens, how often does C follow?*
- **lift(A→C)** = confidence / support(C) — *how much better than chance?* Lift > 1 means positive association,
  lift = 1 means independence. We filter with **lift ≥ 1.1**.

Worked sense-check: with 2,313 students, `min_support = 0.01` means a pattern must appear in ≥23 students (0.01×2313 ≈ 23).

### Apriori vs FP-Growth
- **Apriori**: generate candidate itemsets level by level (size 1, 2, 3…), prune by support, rescan the data
  for each level. Simple, correct, but repeated scans + candidate explosion at low support.
- **FP-Growth**: build a compressed FP-tree of the transactions (shared prefixes stored once), then mine
  recursively without explicit candidate generation. Scales better at low support / large data.
- **Key verified fact for our project:** at every tested support (0.01 / 0.02 / 0.05 / 0.10) on the cohort baskets,
  both algorithms return **identical itemsets** (341–362 rules per CV fold @0.01, identical across algorithms) and near-identical tiny runtimes
  (~0.01–0.02 s). FP-Growth's advantage is asymptotic — at this scale the difference is small.
  Say exactly that; don't oversell.

### From rules to recommendations (`RuleRecommender`)
`fit()` mines rules and keeps only those whose **consequent is a course** (rules predicting `INT:`/`STRONG:`
tags explain interests but cannot be recommended). At prediction time, every rule whose antecedent ⊆ the
student's basket "fires"; a candidate course gets `confidence × lift` of its best firing rule, and that rule
becomes the human-readable `why` ("rule {832960975} → 832945527, confidence 62%, lift 1.8").

## 2. Your code, step by step (`recsys.py`)

| Function | What it does |
|---|---|
| `profile_items(profile, catalog)` | Student → basket (courses + `INT:` + `STRONG:` tags). Shared with Person 3 — don't change its tag prefixes without telling them. |
| `mine_rules(transactions, algorithm, min_support, min_confidence, min_lift, max_len)` | `TransactionEncoder` → one-hot DataFrame → mlxtend `apriori`/`fpgrowth` → `association_rules` (confidence threshold) → lift filter. `max_len=3` keeps rules readable. Returns (itemsets, rules). |
| `RuleRecommender.fit()` | Mines rules; stores `(antecedents, consequents, confidence, lift)` tuples with course consequents only. |
| `RuleRecommender.score(items, candidates)` | Best firing-rule score per candidate + the rule itself as explanation. |
| `RuleRecommender.table()` | Readable rules table sorted by lift — this feeds the Streamlit *Association rules* tab. |

Default parameters in this project: `algorithm="fpgrowth"`, `min_support=0.01` (CV) / `0.02` (app slider default), `min_confidence=0.5`,
`min_lift=1.1`, `max_len=3`. On full-history training baskets (production/CV) this yields ~2,200–2,600 rules per fold.

## 3. Your tasks (checklist)

- [ ] Run notebook §3: reproduce the timing table (both algorithms × 4 supports) and the
      "itemsets identical: True" check. Screenshot both.
- [ ] Capture your top-10 rules table (sorted by lift) — read 2–3 rules aloud and interpret them in plain English.
- [ ] Show threshold sensitivity: what happens to rule count as `min_support` goes 0.01 → 0.10 (341–362/fold → far fewer; notebook timing table)?
- [ ] Demo in the app: Streamlit sidebar → switch Apriori/FP-Growth, move the three sliders, open the *Association rules* tab.
- [ ] Write the report ARM section: baskets → measures (with formulas) → Apriori vs FP-Growth → identical-output verification → limitations.

## 4. Your 3-minute presentation script

> "Each student is a basket of completed courses plus interest tags. We mine association rules of the form
> 'students who took A also took C', measuring support, confidence and lift. Apriori scans level by level;
> FP-Growth compresses the data into a tree and mines without candidates. On our 2,313 students both produce
> exactly the same itemsets at every support tested — I verified set equality in the notebook, not just counts — and runtimes are
> both about a hundredth of a second, because FP-Growth's advantage only appears at scale. At recommendation
> time, rules whose left-hand side the student satisfies vote for courses, scored by confidence times lift,
> and that firing rule becomes the explanation shown to the student."

## 5. Viva Q&A (your part)

1. **Confidence 0.9 but lift 1.0 — good rule?** → No: the consequent is just popular overall. Lift corrects for
   base popularity; we require lift ≥ 1.1.
2. **Why `max_len=3`?** → Longer itemsets explode combinatorially on 54 baskets and produce unreadable rules;
   length ≤3 keeps interpretation and computation sane.
3. **Why do Apriori and FP-Growth agree exactly?** → They are two search strategies for the *same* frequent-itemset
   definition; correctness means identical output, only cost differs. We verified set equality programmatically.
4. **What breaks with `min_support` too low?** → Rule explosion (spurious patterns even at this scale),
   overfitting to noise. Too high → almost no rules fire for real students (coverage collapse).
5. **Why exclude rules predicting `INT:`/`STRONG:` tags from scoring?** → You cannot recommend an interest tag;
   only course consequents are actionable recommendations. Those rules still appear in the full rules table for insight.
6. **Correlation or causation?** → Association ≠ causation: co-enrollment reflects curriculum structure and cohort
   habits. We present rules as evidence + explanation, never as causal claims.
