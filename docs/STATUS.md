# Status on 28 December 2026

**Done:** simulator adapter, attackers, B1 to B7, references, client, cache, resume, 46 tests, all non-LLM experiments, statistics, figures, tables, methodology, outline.

**Yours to run:** 1,560 language-model episodes, about 21,600 calls. Estimated input about 30 M tokens and output about 38 M, assuming 1,500 reasoning tokens per call.

| Model | Calls | At 950 calls per hour |
|---|---|---|
| primary (gpt-oss-120b, low effort) | 17,120 | 18 h |
| second (DeepSeek-V4.1-Flash-thinking-low) | 2,240 | 2.4 h |
| third (GLM-5.3-thinking-high) | 2,240 | 2.4 h |

The 950 is a cautious setting: a Virginia Tech page lists 1,000 calls per hour, while ARC's current API page lists only concurrency limits. Latency at busy times is unknown, so rerun `--stage estimate` with your own measured seconds per call.

**Not tested:** real gateway calls and Windows. The code was tested on Linux with Python 3.10 and against a local server that returns errors, empty replies and rate limits.

**Before the first real call, decide on one prompt sentence.** The belief prompt says "Most hosts are quiet most of the time". That may bias the "mapped" estimate downwards (its true base rate is about 0.65). To remove it, delete that sentence in `RULES` in `dtom/llm/prompts.py`. This does not affect the shipped results. Do it before the first call or not at all.
