# Benchmark results

The latest completed run of each question. The free tier allows only a few questions a day, so rows can come from different days and models; the last column says which.

| Question | Result | Time (s) | Requests | Tokens | Cycles | Sources cited / retrieved | Cited claim sentences | Grounding | Invalid citations removed | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| cspbi3-stability | ok | 246.5 | 14 | 41259 | 2 | 5 / 8 | 86% | 0.69 | 0 | 2026-11-06 models/gemini-3.6-flash |
| cathode-degradation | ok | 290.7 | 12 | 41715 | 2 | 7 / 15 | 88% | 0.69 | 0 | 2026-11-07 models/gemini-3.6-flash |
| crispr-sickle-cell | ok | 110.3 | 6 | 14238 | 0 | 4 / 23 | 93% | 0.68 | 0 | 2026-11-08 models/gemini-3.6-flash |
| ssm-vs-transformers | ok | 178.3 | 5 | 11146 | 0 | 3 / 12 | 94% | 0.73 | 0 | 2026-11-09 models/gemini-3.6-flash |
| weather-hamburg | ok | 15.9 | 2 | 1118 | 0 | 0 / 0 | - | - | 0 | 2026-11-05 models/gemini-3.6-flash |

Completed 5 of 5; passed their check: 5. Gemini requests used by these runs: 39.

Averages over the completed report questions:

- time: 206.4 s (median 212.4 s)
- Gemini requests: 9.2, tokens: 27090.0
- refinement cycles: 1
- sources cited: 4.8
- cited claim sentences (heuristic): 0.901
- grounding score (heuristic): 0.698
- invalid-citation rate before cleanup: 0.0

How to read these numbers, and their limits: see `benchmarks/README.md`.
