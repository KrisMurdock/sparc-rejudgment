# Exploratory GLUE case audit

This audit uses only the complete `conll-diagnostic-v2` run. It does not alter the frozen 549-pair sample, gold labels, prompts, primary estimate, or exclusion rules. After viewing aggregate results, we ranked the 548 source pairs complete for Luna probability feedback versus its peer average by their pair-mean Brier difference. The table inspects the five largest positive and five largest negative differences. This outcome-selected inspection illustrates failure modes and label uncertainty; it is neither a representative sample nor independent annotation. Pair indices refer to the two directed examples in the gitignored selected GLUE data.

| Pair index | Pair Brier delta | Gold directions | Peer-average choices | Luna feedback choices | Single-reader observation |
|---:|---:|---|---|---|---|
| 322 | +1.562 | C/C | C/C | N/N | Attraction to red/orange feeders versus monochromatic sight depends on assumptions about what attraction reveals about color perception; the gold contradiction is disputable. |
| 480 | +1.451 | E/E | E/N | N/N | A strongly exothermic reaction supports a hot medium, but a hot medium need not imply an exothermic reaction. The reverse-direction gold entailment is disputable. |
| 519 | +1.403 | C/C | C/N | N/N | Saying an outcome was "all I ever really wanted" may conflict with dissatisfaction, but subjective satisfaction and the reverse inference are not logically fixed by the text. |
| 360 | +1.332 | C/C | C/C | N/N | The contrast is occupation on May 13 versus long before May 13. This is a more direct temporal conflict, subject to how the "when" clause is read. |
| 290 | +1.312 | E/E | E/E | N/N | "Every lunch hour" and "every day around noon" differ if lunch hours do not occur every day or do not fall near noon; both gold entailments invite scrutiny. |
| 48 | -1.822 | N/N | C/C | N/N | Imagining someone in a Lincoln does not preclude imagining that person in a Mazda. The reviewer preserves this modal distinction. |
| 209 | -0.942 | N/N | E/E | N/N | Present versus past possession of three questions leaves the other time open. |
| 141 | -0.824 | N/N | C/C | N/N | Squash overshadowing beans does not entail or rule out corn overshadowing beans. |
| 510 | -0.792 | N/N | C/C | N/N | The first pleasurable and first displeasurable interactions can each occur at age seventeen; the two descriptions need not contradict. |
| 29 | -0.745 | N/N | C/C | C/N | "Some" versus "all" context words and unspecified versus "many" negatives mix quantifier changes; the reverse gold neutral label may be arguable. |

`C`, `E`, and `N` abbreviate contradiction, entailment, and neutral. The displayed choices follow the selected sample's direction order. These notes are not gold-label corrections. Several maximum-loss cases are knowledge-tagged and may combine a real reviewer failure with disputed entailment or contradiction assumptions. Maximum-gain cases include clear neutral relations where peer averaging instead chose contradiction or entailment. Both observations are compatible with Luna's pre-existing neutral preference; they do not establish a mechanism.

Two post-hoc influence checks keep the original primary estimate unchanged. Dropping the five *largest positive* pair contributions leaves a descriptive mean Brier difference of +0.0704 across 543 pairs, compared with +0.0826 across all 548 complete pairs. Among the 406 complete pairs **without** a knowledge tag, the descriptive mean is +0.0353. Neither selected subset has a pre-specified inferential interval. A publication claim about disputed cases or a linguistic mechanism would require a blinded, multi-annotator rubric fixed before reviewing model outputs.
