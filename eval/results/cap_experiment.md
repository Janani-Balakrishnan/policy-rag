## Per-document cap on the final top 5 (rerank@15)

|  | hit@5 | recall@5 | MRR |
|---|---|---|---|
| no cap | 0.96 | 0.94 | 0.94 |
| cap 3 | 0.96 | 0.94 | 0.94 |
| cap 2 | 0.96 | 0.94 | 0.94 |

Per type: hit / recall / MRR

|  | single | cross_doc | code | role | paraphrase |
|---|---|---|---|---|---|
| no cap | 1.00 / 1.00 / 1.00 | 1.00 / 0.89 / 0.83 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.78 | 1.00 / 1.00 / 1.00 |
| cap 3 | 1.00 / 1.00 / 1.00 | 1.00 / 0.89 / 0.83 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.78 | 1.00 / 1.00 / 1.00 |
| cap 2 | 1.00 / 1.00 / 1.00 | 1.00 / 0.89 / 0.83 | 1.00 / 1.00 / 1.00 | 0.75 / 0.75 / 0.79 | 1.00 / 1.00 / 1.00 |

## Gate (c) at T_rerank=0.0, T_vector=0.674

|  | false not-found | ids (reason) | false answer | cross_doc documents in context |
|---|---|---|---|---|
| no cap | 2/23 | g18(gate), g22(retrieval) | 3/9 | g19 2/3, g20 2/2, g21 2/2 |
| cap 3 | 2/23 | g18(gate), g22(retrieval) | 3/9 | g19 2/3, g20 2/2, g21 2/2 |
| cap 2 | 2/23 | g18(gate), g22(retrieval) | 3/9 | g19 2/3, g20 2/2, g21 2/2 |

## g19: I'm resigning. What happens to my laptop, my unused annual leave and my health insurance?
expected documents: Nexora_Employee_Insurance_Policy.pdf, Nexora_IT_Asset_and_Laptop_Policy.pdf, Nexora_Leave_Policy.pdf

- no cap: Leave p2 (-5.8), Leave p4 (-6.0)*, Leave p3 (-7.3), Employee p12 (-7.9)*, Leave p2 (-8.7)
- cap 3: Leave p2 (-5.8), Leave p4 (-6.0)*, Leave p3 (-7.3), Employee p12 (-7.9)*, Employee p11 (-8.9)*
- cap 2: Leave p2 (-5.8), Leave p4 (-6.0)*, Employee p12 (-7.9)*, Employee p11 (-8.9)*, IT p2 (-11.0)
  (* = expected page)
