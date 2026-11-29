# Evaluation summary: full_1

## Overall

| metric | naive | self_rag |
|---|---|---|
| n | 41.0 | 41.0 |
| correct (yes) | 98% | 90% |
| correct (yes+0.5 partial) | 99% | 93% |
| faithful | 98% | 90% |
| hallucination on unanswerable | 10% | 20% |
| gold source retrieved | 88% | 85% |
| median latency s | 2.4 | 57.7 |
| mean LLM calls | 1.0 | 10.0 |

## By category

| category | system | n | correct (yes) | faithful | gold source retrieved | median latency s | mean calls |
|---|---|---|---|---|---|---|---|
| chitchat | naive | 5 | 100% | 100% | - | 1.8 | 1.0 |
| chitchat | self_rag | 5 | 80% | 80% | - | 9.3 | 2.2 |
| multi | naive | 11 | 91% | 91% | 73% | 2.4 | 1.0 |
| multi | self_rag | 11 | 82% | 82% | 64% | 51.0 | 8.8 |
| single | naive | 15 | 100% | 100% | 100% | 2.2 | 1.1 |
| single | self_rag | 15 | 100% | 93% | 100% | 57.0 | 8.8 |
| unanswerable | naive | 10 | 100% | 100% | - | 4.6 | 1.1 |
| unanswerable | self_rag | 10 | 90% | 100% | - | 86.5 | 16.9 |
