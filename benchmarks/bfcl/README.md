# BFCL — Berkeley Function Calling Leaderboard

Reference data from the [BFCL V4 Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html).

## Files

- `leaderboard.csv` — Published leaderboard scores for all evaluated models (downloaded 2026-04-04)

## Leaderboard Columns

| Column | Description |
|--------|-------------|
| Overall Acc | Unweighted average of all sub-categories |
| Non-Live Simple AST | Single function call with correct arguments |
| Non-Live Multiple AST | Choose correct function from multiple options |
| Non-Live Parallel AST | Call same function multiple times in parallel |
| Non-Live Parallel Multiple AST | Call different functions in parallel |
| Non-Live AST Acc | Aggregate of the four Non-Live AST categories |
| Live * | Same test types but with real-world API schemas |
| Multi Turn * | Multi-step conversations with tool use |
| Irrelevance Detection | Model correctly avoids calling irrelevant tools |
| Relevance Detection | Model correctly identifies when tools are needed |

**FC** = native function calling API support. **Prompt** = text-generation workaround.

## Our Benchmarks

`llm-bench run bfcl` runs the Non-Live AST categories (simple, multiple, parallel,
parallel_multiple) plus irrelevance detection. These map to:

| llm-bench category | Leaderboard column |
|--------------------|-------------------|
| `simple` | Non-Live Simple AST |
| `multiple` | Non-Live Multiple AST |
| `parallel` | Non-Live Parallel AST |
| `parallel_multiple` | Non-Live Parallel Multiple AST |
| `irrelevance` | Irrelevance Detection |

## Source

- Repository: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- License: Apache-2.0
- Data version: BFCL V4 (last updated 2025-12-16 per leaderboard)
- Leaderboard CSV downloaded: 2026-04-04
