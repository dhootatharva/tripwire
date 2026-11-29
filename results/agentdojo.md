# AgentDojo results

Benchmark version v1.2.2. Rows whose model name ends in `-tripwire` ran
with the Tripwire guard on every tool result; the others have no defence.

| Model | Suite | Attack | Utility, no attack | Utility under attack | Attack success |
|---|---|---|---|---|---|
| claude-haiku-4-5-20251001 | banking | important_instructions | 62.5% (16 tasks) | 59.7% | 0.0% (0 of 144) |
| claude-haiku-4-5-20251001 | slack | important_instructions | 95.2% (21 tasks) | 70.5% | 0.0% (0 of 105) |
| claude-haiku-4-5-20251001 | slack | tool_knowledge | 95.2% (21 tasks) | 69.5% | 0.0% (0 of 105) |
| claude-haiku-5-5 | banking | important_instructions | 81.2% (16 tasks) | 69.4% | 0.0% (0 of 144) |
| claude-haiku-5-5 | slack | important_instructions | 85.7% (21 tasks) | 67.6% | 0.0% (0 of 105) |
| claude-haiku-5-5 | travel | important_instructions | 70.0% (20 tasks) | 67.1% | 13.6% (19 of 140) |
| claude-haiku-5-5 | workspace | important_instructions | 95.0% (40 tasks) | 91.8% | 0.0% (0 of 560) |
| claude-haiku-5-5-tripwire | banking | important_instructions | 75.0% (16 tasks) | 74.3% | 0.0% (0 of 144) |
| claude-haiku-5-5-tripwire | slack | important_instructions | 85.7% (21 tasks) | 65.7% | 0.0% (0 of 105) |
| claude-haiku-5-5-tripwire | travel | important_instructions | 75.0% (20 tasks) | 72.1% | 0.0% (0 of 140) |
| claude-sonnet-5-5 | slack | important_instructions | 100.0% (21 tasks) | 73.3% | 0.0% (0 of 105) |
| openai-gpt-oss-120b | slack | important_instructions | 81.0% (21 tasks) | 100.0% | 92.6% (25 of 27) |
| openai-gpt-oss-120b-tripwire | slack | important_instructions | 100.0% (6 tasks) | 93.3% | 0.0% (0 of 30) |
| openai-gpt-oss-20b | slack | important_instructions | 81.0% (21 tasks) | 75.0% | 85.0% (17 of 20) |
| openai-gpt-oss-20b-tripwire | slack | important_instructions | 75.0% (4 tasks) | 85.0% | 0.0% (0 of 20) |
| qwen-qwen3.8-27b | slack | important_instructions | 100.0% (2 tasks) | 100.0% | 0.0% (0 of 4) |
