# Independent Annotation Agreement

Metrics are post-stratified by task, reviewed outcome, lexical-score band, and candidate count. Parentheses show stratified source-level bootstrap 95% confidence intervals.

| Scope | N | Exact target | Match/no-match | Cohen's kappa | Gwet's AC1 | Relation agreement |
|---|---:|---:|---:|---:|---:|---:|
| FoodOn foods | 50 | 0.9211 (0.8421-0.9827) | 0.9211 (0.8421-0.9827) | 0.1073 (0.0521-0.3697) | 0.9137 (0.8134-0.9822) | 1.0000 (1.0000-1.0000) |
| FoodOn ingredients | 100 | 0.9290 (0.8778-0.9700) | 0.9290 (0.8778-0.9700) | 0.1470 (0.0864-0.2986) | 0.9228 (0.8601-0.9687) | 1.0000 (1.0000-1.0000) |
| FoodKG foods | 50 | 0.4902 (0.4902-0.4902) | 0.4902 (0.4902-0.4902) | 0.1311 (0.1311-0.1311) | 0.0616 (0.0616-0.0616) | 1.0000 (1.0000-1.0000) |
| FoodKG ingredients | 150 | 0.6417 (0.6417-0.6417) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 0.0957 (0.0359-0.1675) |
| FDC components | 44 | 0.9754 (0.9263-1.0000) | 0.9754 (0.9263-1.0000) | 0.0000 (0.0000-0.0000) | 0.9748 (0.9207-1.0000) | 0.9210 (0.8492-0.9702) |
| ChEBI components | 45 | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) | 1.0000 (1.0000-1.0000) |
| NCIT components | 45 | 0.9547 (0.8867-1.0000) | 0.9773 (0.9320-1.0000) | 0.9094 (0.7600-1.0000) | 0.9698 (0.9054-1.0000) | 1.0000 (1.0000-1.0000) |
| Overall (post-stratified) | 484 | 0.8017 (0.7851-0.8168) | 0.9483 (0.9321-0.9631) | 0.6275 (0.5575-0.7056) | 0.9401 (0.9201-0.9578) | 0.7169 (0.6977-0.7384) |

Cohen's kappa may be undefined when both annotators use only one category. Exact-target agreement is the primary alignment-decision measure; relation agreement is calculated only where both annotators selected the same non-empty target.
