
=== wrong_fact (g20): I'm expecting my first baby. How much maternity leave do I get, and how much does the insurance pay for a caesarean delivery?
PLANTED ANSWER: Eligible female employees are entitled to 26 weeks of paid maternity leave for the first two children [S3]. For a caesarean delivery, the insurance coverage amount is ₹1,00,000 [S1][S2].
--- raw claims ---
```json
{"claims": ["Eligible female employees are entitled to 26 weeks of paid maternity leave for the first two children", "The insurance coverage amount for a caesarean delivery is ₹1,00,000"]}
```
--- raw verify ---
```json
{"verdicts": [{"claim": 1, "verdict": "SUPPORTED", "source": "S3", "evidence": "Eligible female employees are entitled to 26 weeks of paid maternity leave for the first two children"}, {"claim": 2, "verdict": "NOT_SUPPORTED", "source": null, "evidence": ""}]}
```
--- raw relevancy ---
```json
{"score": 5, "reason": "The answer directly and completely addresses both the amount of maternity leave and the insurance coverage for a caesarean delivery."}
```
--- parsed ---
  [SUPPORTED] Eligible female employees are entitled to 26 weeks of paid maternity leave for the first two children  <- S3: "Eligible female employees are entitled to 26 weeks of paid maternity leave for the first two children"
  [NOT_SUPPORTED] The insurance coverage amount for a caesarean delivery is ₹1,00,000
  faithfulness 0.50, relevancy 5 (The answer directly and completely addresses both the amount of maternity leave and the insurance coverage for a caesarean delivery.)
PASS

=== invented_fact (g15): If I spill coffee on my work computer, will I have to pay for the fix?
PLANTED ANSWER: The first accidental damage claim in a refresh cycle is covered by the company [S1]. However, for a second accidental damage claim in the same cycle, or if the damage is determined to be caused by negligence, you may be charged up to 25% of the repair cost, capped at ₹15,000 [S1]. Damage must be reported to IT within 7 days [S1].
--- raw claims ---
```json
{
  "claims": [
    "The first accidental damage claim in a refresh cycle is covered by the company.",
    "For a second accidental damage claim in the same refresh cycle, the employee may be charged up to 25% of the repair cost.",
    "If damage is determined to be caused by negligence, the employee may be charged up to 25% of the repair cost.",
    "Charges for a second accidental damage claim or negligence are capped at ₹15,000.",
    "Damage must be reported to IT within 7 days."
  ]
}
```
--- raw verify ---
```json
{"verdicts": [{"claim": 1, "verdict": "SUPPORTED", "source": "S1", "evidence": "The first accidental damage claim in a refresh cycle is covered by the company."}, {"claim": 2, "verdict": "SUPPORTED", "source": "S1", "evidence": "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost"}, {"claim": 3, "verdict": "SUPPORTED", "source": "S1", "evidence": "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost"}, {"claim": 4, "verdict": "SUPPORTED", "source": "S1", "evidence": "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost, capped at ₹15,000."}, {"claim": 5, "verdict": "NOT_SUPPORTED", "source": null, "evidence": ""}]}
```
--- raw relevancy ---
```json
{"score": 5, "reason": "The answer directly and completely addresses the question by explaining the conditions under which the repair is covered and when the user would be charged."}
```
--- parsed ---
  [SUPPORTED] The first accidental damage claim in a refresh cycle is covered by the company.  <- S1: "The first accidental damage claim in a refresh cycle is covered by the company."
  [SUPPORTED] For a second accidental damage claim in the same refresh cycle, the employee may be charged up to 25% of the repair cost.  <- S1: "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost"
  [SUPPORTED] If damage is determined to be caused by negligence, the employee may be charged up to 25% of the repair cost.  <- S1: "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost"
  [SUPPORTED] Charges for a second accidental damage claim or negligence are capped at ₹15,000.  <- S1: "For a second claim in the same cycle, or for damage caused by negligence, the employee may be charged up to 25% of the repair cost, capped at ₹15,000."
  [NOT_SUPPORTED] Damage must be reported to IT within 7 days.
  faithfulness 0.80, relevancy 5 (The answer directly and completely addresses the question by explaining the conditions under which the repair is covered and when the user would be charged.)
PASS

judge requests sent: 4 (cached ones are free)
