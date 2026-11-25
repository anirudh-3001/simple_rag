---
okf_version: "0.2"
---

# Insurance trend knowledge

The domain knowledge behind the Insurance Trend Analyzer, as an Open Knowledge Format (OKF v0.2) bundle.
The pipeline reads its taxonomy, risk rules and relevance vocabulary from here, and gives the
relevant pages to the LLM when it writes trend analyses.

# Subdirectories

* [categories](categories/index.md) - The 10 insurance trend categories, their keywords and marketing guidance.
* [risk](risk/index.md) - HIGH / MEDIUM / LOW compliance risk levels, trigger terms and required actions.
* [vocabulary](vocabulary/index.md) - General insurance words used by the relevance filter.
* [policies](policies/index.md) - Campaign compliance guidelines (example; replace with your own).
