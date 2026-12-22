# Thinking budgets

2026-12-21, Elena 0.9 on one RTX PRO 6000 Max-Q, MTP on. Temperature 1.0, top_p 1.0, min_p 0.005,
16,384-token limit, one run per setting. The runs without a budget used the default configuration;
the runs with one used `--enable-strict-thinking` and `SGLANG_MAX_THINK_TOKENS=1000000`, which is what
`THINK_BUDGETS=1` sets.

## Is the budget obeyed?

One counting problem, low and high effort, two seeds each. Reasoning tokens:

| configuration | budget 64 | budget 300 |
|---|---|---|
| default | 3,336 to 12,980 (ignored) | 4,344 to 12,181 (ignored) |
| `--enable-strict-thinking` only | 1,932 to 15,433 (ignored) | 2,828 to 16,384 (ignored) |
| the flag and `SGLANG_MAX_THINK_TOKENS=1000000` | 65, every run | 301, every run |

## Long documents

Eight public RFCs (4271, 5321, 7540, 8446, 8555, 9000, 9110, 9293), two review questions each.

| effort | budget | answered | hit the 16,384 limit with no answer |
|---|---|---:|---:|
| low | 1,500 | 16 of 16 | 0 |
| low | 3,000 | 16 of 16 | 0 |
| high | 3,000 | 16 of 16 | 0 |
| low | none | 5 of 16 | 11 |
| high | none | 6 of 16 | 10 |

## Hard math

80 MATH-500 questions, levels 4 and 5. Scored automatically, then every miss read by hand.

| effort | budget | correct |
|---|---|---:|
| low | 150 | 67 |
| high | 150 | 65 |
| high | 1,024 | 74 |
| low | none | 79 |
| high | none | 79 |
