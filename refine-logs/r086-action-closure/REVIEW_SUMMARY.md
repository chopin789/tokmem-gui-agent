# Review Summary

**Problem:** Build a novel, nontrivial GUI-agent method that improves offline
benchmarks without simulator access or policy-backbone retraining.  
**Initial approach:** Close counterfactual action banks under finite legal
structure and use one candidate verifier.  
**Date:** 2026-08-16  
**Rounds:** 4 / 5  
**Final score:** 8.7 / 10  
**Final verdict:** READY

## Problem Anchor

- **Bottom-line problem:** “最重要的就是提出一个具备一定新颖性，不要过于简单，然后能在某些 benchmark 上涨点即可。”
- **Bottleneck:** A verifier cannot recover a correct action absent from the
  generated bank.
- **Constraints:** No simulator, proof requirement, policy finetuning, new
  memory stack, or post-hoc selector pile-up.
- **Success condition:** Realized episode-disjoint gains on multiple benchmarks
  with a compute-aware deployment mode.

## Round-by-Round Resolution Log

| Round | Main concern | Resolution | Result |
|---:|---|---|---|
| 1 | Factor candidates had support headroom but lacked a precise verifier interface and realized evidence. | Made candidates donor-aware, fixed parsing/masking/deduplication, and ran episode-disjoint Cross-Task selection. | Direct holistic realization failed; support remained real. |
| 2 | The first factor scorer was net negative and further threshold tuning would become post-hoc. | Replaced sparse holistic scoring with FAV's two source-trained component heads and frozen raw donor product. | Cross-Task became positive in all three seeds. |
| 3 | FAV had only modest development evidence and needed an untouched transfer gate. | Froze the exact source-only Cross-Website protocol and prohibited target repair. | Gate returned `-1/+1/-1`; registered FAIL. |
| 4 | Determine whether removing the unsupported extension leaves a paper-level method. | Bounded FAV to the negative study and froze grammar closure + shared verifier + CEV. | `8.7/10`, READY; no evidence-critical work remains. |

## Overall Evolution

- The project moved from broad memory-source control to a sharper candidate-
  support bottleneck.
- The validated method now has one dominant mechanism: finite legal grammar
  closure before shared verification.
- A separate grammar gate and typed override were rejected when they did not
  justify extra architecture; one verifier remains.
- CEV stayed subordinate as a compute controller rather than becoming a second
  paper thesis.
- The failed FAV transfer was accepted under its frozen rule.  This removed an
  unsupported positive claim without weakening the three-benchmark grammar-
  closure result.

## Final Status

- **Anchor:** preserved.
- **Focus:** tight—grammar closure + shared verifier is primary; CEV is support.
- **Modernity:** appropriately inference-time and frozen-foundation-model based,
  without adding an unnecessary trainable generator.
- **Strongest evidence:** matched gains of `+4.09/+2.18/+7.37 pp` on Odyssey,
  AC-High, and MobiBench extra, with all nine paired clustered intervals
  positive.
- **Highest remaining assumption:** the ten-action grammar covers an important
  fraction of support holes beyond the current cached mobile suite.
- **Non-critical work in flight:** corrected official GUI-Odyssey replication.

## Canonical Records

- Clean proposal: [FINAL_PROPOSAL.md](FINAL_PROPOSAL.md)
- Score evolution: [score-history.md](score-history.md)
- Round reviews: [round 1](round-1-review.md), [round 2](round-2-review.md),
  [round 3](round-3-review.md), [round 4](round-4-review.md)
- Frozen fresh gate: [cross-website-frozen-protocol.md](cross-website-frozen-protocol.md)
