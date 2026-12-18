# Models used in Green Router (as of 3 Dec 2026)

Three groups: API models the router chooses between, local models that were metered, and supporting models that never answer users.

Keep apart: **estimated** energy (API models, EcoLogits 0.12.0) and **measured** energy (local models, GPU + CPU on a laptop).

## 1. API models (via OpenRouter, energy estimated)

Accuracy is the share of answers an AI judge (Claude Sonnet 5.5) marked correct and complete on Korean questions. Prices are per 1M output tokens.

| Model | In live router pool | Questions labelled | Correct | Est. Wh per answer | Est. Wh per 1k tokens (range) | $ per 1M output | Model size known? |
|---|---|---|---|---|---|---|---|
| gpt-4o-mini | Yes | 549 | 64.5% | 0.0081 | 0.060 (0.055–0.066) | 0.60 | Guessed by EcoLogits |
| gpt-oss-120b | Yes | 249 | 57.0% | 0.1316 | 0.285 | 0.187 | Published |
| Gemini 3.1 Flash-Lite | Yes | 549 | 80.5% | 0.0415 | 0.245 (0.06–0.43) | 1.50 | Guessed by EcoLogits |
| GPT-5.6 Luna | Yes | 249 | 92.4% | 0.2269 | 0.569 (0.47–0.66) | 1.20 | Guessed by EcoLogits |
| GPT-5.6 Terra | Yes | 249 | 93.6% | 0.6639 | 1.688 (1.21–2.17) | 12.00 | Guessed by EcoLogits |
| gpt-4o, concise instruction | Yes | 249 | 83.1% | 0.2263 | 1.61 (1.21–2.01) | 10.00 | Guessed by EcoLogits |
| gpt-4o, no instruction (**baseline**) | Baseline for savings | 249 | not graded | 0.4705 | 1.61 (1.21–2.01) | 10.00 | Guessed by EcoLogits |
| Gemma 3 27B | No | 100 | 74.0% | 0.0149 | 0.094 | 0.45 | Published |
| EXAONE 3.5 7.8B | No | 100 | 63.0% | 0.0165 | 0.074 | 0.08 | Published |
| EXAONE 3.5 2.4B | No | 100 | 43.0% | 0.0162 | 0.069 | 0.10 | Published |

- The earlier fixed ladder was gpt-4o-mini → Gemini 3.1 Flash-Lite → GPT-5.6 Luna → GPT-5.6 Terra.
- Models labelled on 100 questions are not directly comparable with those labelled on 249 or 549; the 100 were an easier, purpose-written set.
- Claude Haiku 5.5 and Gemini 3.1 Pro were also tested, for the price-versus-energy examples only. They are not in this table or in the router.

## 2. Local models (Ollama on a laptop, energy measured)

250 English benchmark questions (MMLU and GSM8K) graded against answer keys. Energy is GPU plus CPU package energy per answer, idle power subtracted, on an RTX 4070 Laptop GPU (8 GB).

| Model | Correct | Measured mWh per answer | Hosted list price, $ per 1M output | Used in |
|---|---|---|---|---|
| Gemma 3 1B | 39.2% | 9.1 | no hosted price (proxy used) | First measured run |
| EXAONE 3.5 2.4B | 63.2% | 33.3 | no hosted price (proxy used) | First measured run |
| Llama 3.2 3B | 68.8% | 18.7 | 0.33 | Price-versus-energy run |
| Gemma 3 4B | 70.0% | 38.8 | 0.10 | Price-versus-energy run |
| Llama 3.1 8B | 76.4% | 56.8 | 0.08 | Both runs |
| Mistral Nemo 12B | 76.4% | 90.4 | 0.03 | Price-versus-energy run |
| Gemma 3 12B (reference) | 82.8% | 211.7 | 0.15 | Both runs |

- Hosted prices are OpenRouter list prices looked up on 3 Dec 2026. The energy is local, so price and energy do not come from the same machine.
- Gemma 3 12B does not fit fully in the 8 GB GPU: about two thirds of its measured energy was CPU (142 of 212 mWh). Its energy on a datacentre GPU would be lower relative to the others.
- EXAONE 3.5 2.4B and 7.8B were also measured earlier for energy per 1,000 tokens: 0.180 and 0.403 Wh.

## 3. Supporting models (never answer users)

| Model | What it does |
|---|---|
| Claude Sonnet 5.5 (via OpenRouter) | Judge: marks each answer correct and complete or not, on the Korean questions |
| bge-m3 (local) | Text embeddings for the answer-checker and for grouping questions by meaning |
| RouteLLM pretrained BERT router (local, unmodified) | One input to our classifiers, and the router we compare against |

Sources: `results/models.csv`, `results/measured_models.csv`, `results/measured_price_models.csv`.
