# Evaluation summary: groq_1

## Overall

| metric | naive | self_rag |
|---|---|---|
| n | 63.0 | 63.0 |
| correct (yes) | 89% | 92% |
| correct (yes+0.5 partial) | 90% | 94% |
| faithful | 100% | 100% |
| hallucination on unanswerable | 0% | 0% |
| gold source retrieved | 89% | 80% |
| median latency s | 1.9 | 51.3 |
| mean LLM calls | 1.0 | 3.9 |

## By tier (base = original questions, hard = near-duplicate distractor questions)

| tier | system | n | correct (yes) | faithful | gold source retrieved | median latency s | mean calls |
|---|---|---|---|---|---|---|---|
| base | naive | 41 | 90% | 100% | 85% | 1.5 | 1.0 |
| base | self_rag | 41 | 98% | 100% | 81% | 51.8 | 3.8 |
| hard | naive | 22 | 86% | 100% | 95% | 3.1 | 1.0 |
| hard | self_rag | 22 | 82% | 100% | 79% | 51.3 | 4.2 |

## By category

| category | system | n | correct (yes) | faithful | gold source retrieved | median latency s | mean calls |
|---|---|---|---|---|---|---|---|
| chitchat | naive | 5 | 40% | 100% | - | 1.9 | 1.0 |
| chitchat | self_rag | 5 | 100% | 100% | - | 7.0 | 2.0 |
| multi | naive | 18 | 89% | 100% | 72% | 2.4 | 1.0 |
| multi | self_rag | 18 | 89% | 100% | 61% | 51.3 | 4.1 |
| single | naive | 28 | 93% | 100% | 100% | 1.5 | 1.0 |
| single | self_rag | 28 | 93% | 100% | 93% | 52.0 | 4.0 |
| unanswerable | naive | 12 | 100% | 100% | - | 2.3 | 1.0 |
| unanswerable | self_rag | 12 | 92% | 100% | - | 51.8 | 4.3 |
