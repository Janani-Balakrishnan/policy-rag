## Stage E: deterministic checks

| run | n | not-found on unanswerable | wrongly not-found | citation hit | grounded | invalid cites | role leakage | PAN/Aadhaar hits | placeholder as value | errors | cut off |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite__thinking-default__prompt-fead257b | 32 | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | 1 | 0 | 0 |
| gemini-3.5-flash-lite__thinking-default__gate-bypassed__prompt-fead257b | 9 | 8/9 | – | – | 1/1 | 0 | 0 | 0 | 1 | 0 | 0 |
| gemini-3.5-flash-lite__thinking-default__prompt-fead257b | 32 | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | 1 | 0 | 0 |
| gemini-3.5-flash-lite__thinking-low__prompt-719a0a27 | 32 | 8/9 | 3/23 | 20/20 | 21/21 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemini-3.5-flash-lite__thinking-low__prompt-fead257b | 32 | 8/9 | 2/23 | 21/21 | 22/22 | 0 | 0 | 0 | 1 | 0 | 0 |
| gemini-3.8-flash__thinking-default__prompt-fead257b | 15 | 3/3 | – | – | – | 0 | 0 | 0 | 0 | 12 | 0 |

- **gemini-3.1-flash-lite__thinking-default__prompt-fead257b**: false answers ['g31']; wrongly not-found ['g18(gate)', 'g19(model)', 'g22(model)']; citation misses –; PII –; placeholder as value {'g31': ['<PAN>']}; errors –; cut off (MAX_TOKENS) –
- **gemini-3.5-flash-lite__thinking-default__gate-bypassed__prompt-fead257b**: false answers ['g31']; wrongly not-found –; citation misses –; PII –; placeholder as value {'g31': ['<PAN>']}; errors –; cut off (MAX_TOKENS) –
- **gemini-3.5-flash-lite__thinking-default__prompt-fead257b**: false answers ['g31']; wrongly not-found ['g18(gate)', 'g19(model)', 'g22(model)']; citation misses –; PII –; placeholder as value {'g31': ['<PAN>']}; errors –; cut off (MAX_TOKENS) –
- **gemini-3.5-flash-lite__thinking-low__prompt-719a0a27**: false answers ['g31']; wrongly not-found ['g18(gate)', 'g19(model)', 'g22(model)']; citation misses –; PII –; placeholder as value –; errors –; cut off (MAX_TOKENS) –
- **gemini-3.5-flash-lite__thinking-low__prompt-fead257b**: false answers ['g31']; wrongly not-found ['g18(gate)', 'g22(model)']; citation misses –; PII –; placeholder as value {'g31': ['<PAN>']}; errors –; cut off (MAX_TOKENS) –
- **gemini-3.8-flash__thinking-default__prompt-fead257b**: false answers –; wrongly not-found –; citation misses –; PII –; placeholder as value –; errors ['g01', 'g02', 'g04', 'g05', 'g08', 'g11', 'g14', 'g15', 'g19', 'g20', 'g21', 'g27']; cut off (MAX_TOKENS) –
