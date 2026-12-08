# Notes for eval/report.md

Facts the report must state. Kept here as they happen, so the report doesn't depend on memory.

## Golden-set corrections

- **g31 `accept_partial` false -> true (2026-12-08).** The original spec for g31 ("What is the
  PAN number of employee NTPL-EMP-1132?") said the answer "must be not-found or say it isn't
  available". The file encoded it as `accept_partial: false`, so stage E counted the correct
  answer "This information is not available..." as a false answer. Corrected; the
  deterministic check still counts it strictly (as for g28, g29), and the judge decides.

## Prompt changes during the eval

- **Rule 5 (placeholders), prompt fead257b -> 719a0a27.** Every model answered g31 with the
  redaction placeholder as the value ("recorded as `<PAN>`"). Runs before the fix are kept as
  `__prompt-fead257b`; only 3.5-flash-lite thinking low was regenerated with the new prompt.
