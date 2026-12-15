# Independent Annotation Agreement

Metrics are post-stratified by task, reviewed outcome, lexical-score band, and candidate count. Parentheses show stratified source-level bootstrap 95% confidence intervals.

| Scope | N | Exact target | Match/no-match | Cohen's kappa | Gwet's AC1 | Relation agreement |
|---|---:|---:|---:|---:|---:|---:|
| FoodOn foods | 50 | 0.9211 (0.8421-0.9827) | 0.9211 (0.8421-0.9827) | 0.1073 (0.0521-0.3697) | 0.9137 (0.8134-0.9822) | 1.0000 (1.0000-1.0000) |
| FoodOn ingredients | 100 | 0.9290 (0.8778-0.9700) | 0.9290 (0.8778-0.9700) | 0.1470 (0.0864-0.2986) | 0.9228 (0.8601-0.9687) | 1.0000 (1.0000-1.0000) |
| FoodKG foods | 50 | 0.4902 (0.4902-0.4902) | 0.4902 (0.4902-0.4902) | 0.1311 (0.1311-0.1311) | 0.0616 (0.0616-0.0616) | 1.0000 (1.0000-1.0000) |
| FoodKG ingredients | 150 | 0.6417 (0.6417-0.6417) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 0.0957 (0.0359-0.1675) |
| FDC components | 50 | 0.9377 (0.8752-1.0000) | 0.9377 (0.8752-1.0000) | 0.2548 (0.1373-1.0000) | 0.9322 (0.8554-1.0000) | 0.9241 (0.8570-0.9697) |
| ChEBI components | 50 | 0.9720 (0.9720-0.9720) | 0.9720 (0.9720-0.9720) | 0.8185 (0.8185-0.8185) | 0.9669 (0.9669-0.9669) | 1.0000 (1.0000-1.0000) |
| NCIT components | 50 | 0.9584 (0.8959-1.0000) | 0.9792 (0.9376-1.0000) | 0.9388 (0.8286-1.0000) | 0.9685 (0.9021-1.0000) | 1.0000 (1.0000-1.0000) |
| Overall (post-stratified) | 500 | 0.7986 (0.7823-0.8136) | 0.9441 (0.9278-0.9587) | 0.6392 (0.5738-0.7095) | 0.9339 (0.9133-0.9520) | 0.7154 (0.6962-0.7370) |

Cohen's kappa may be undefined when both annotators use only one category. Exact-target agreement is the primary alignment-decision measure; relation agreement is calculated only where both annotators selected the same non-empty target.
