# Round 4 Method Review

## Parsed scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9.2 |
| Method Specificity | 9.3 |
| Contribution Quality | 8.1 |
| Frontier Leverage | 8.2 |
| Feasibility | 9.0 |
| Validation Focus | 9.2 |
| Venue Readiness | 7.8 |
| **Weighted overall** | **8.7** |

**Verdict:** READY

## Parsed decision

Freeze VERA-v5 grammar-closed counterfactual verification, the shared verifier,
and CEV as the paper method.  The preregistered Cross-Website result is the
stopping boundary for the FAV realization: retain its support evidence and
report the failed transfer as a negative boundary study, but do not tune or
promote it.  No evidence-critical experiment remains for the bounded v5 claim.

<details>
<summary>Full raw review</summary>

OVERALL: 8.7/10  
VERDICT: READY

Scores:

- Problem Fidelity: 9.2
- Method Specificity: 9.3
- Contribution Quality: 8.1
- Frontier Leverage: 8.2
- Feasibility: 9.0
- Validation Focus: 9.2
- Venue Readiness: 7.8

I read the full Round 3 proposal, the full Round 3 review, and the frozen
Cross-Website protocol. This is the first version of the line that I would call
method-ready rather than refinement-ready.

The decisive improvement is not a new positive result; it is that the proposal
now cuts away the unsupported branch cleanly. The registered Cross-Website FAV
test failed exactly under the frozen rule it was supposed to satisfy: matched
deltas `-1/+1/-1`, pooled mean `-0.03 pp`, clustered CI `[-1.14, +1.14] pp`,
with no formula change. That is the correct stopping point. Because the writeup
accepts that failure and demotes FAV to a boundary study instead of trying to
rescue it, the remaining paper spine becomes substantially cleaner and
stronger.

The surviving positive method is coherent and method-level:

- complementary memory interventions create a candidate bank;
- the bank has measured support holes;
- a fixed legal grammar closes those holes at zero decode cost;
- one shared verifier scores generated and grammar candidates jointly;
- CEV allocates only the expensive joint drafts.

That is a real inference-time method, not just a benchmark-local tweak. The list
of ten primitives is simple, but the contribution is not “we added
HOME/BACK/SCROLL.” The contribution is support-closed verification for frozen
GUI policies, with a measured support bottleneck, a finite closure operator, a
matched verifier comparison, and a compute-aware deployment story. The
evidence is also now unusually disciplined for a method of this size: three
mobile benchmarks, nine positive seed-wise clustered intervals for closure
gains, explicit support-oracle audits, and a fresh source-trained Cross-Website
result showing that the general shared-verification backbone transfers at
`+3.93 pp` over strongest fixed with all three seed intervals positive.

So on the main question: yes, the simplified positive method is
ICLR-method-level, provided the paper keeps the claim bounded exactly as
written. It is not a universal GUI reasoning framework. It is an offline,
simulator-free method for frozen GUI policies on cached benchmarks that repairs
candidate support before selection and trades compute with a learned expansion
controller. Within that scope, it is strong enough.

What especially helps is that the negative FAV result is not wasted. It
sharpens the causal claim instead of muddying it. The paper can now say:

- support creation alone is not enough;
- some support-completion interfaces transfer and some do not;
- grammar closure plus shared verification is validated;
- donor-composed factor scoring is not shift-stable enough to claim.

That actually makes the positive method look more trustworthy, not less.

My main remaining caution is about overclaiming contribution size. The method
is elegant and well evidenced, but it is still a narrow intervention over a
frozen policy rather than a new end-to-end GUI agent architecture. If the
abstract and intro sell it as a broad GUI intelligence advance, reviewers will
push back. If it is sold as a support-first inference method with strong
mechanism audits and clean failure boundaries, it is credible.

Weaknesses below 7:
- None.

Simplification Opportunities:
- The current simplification is the right one.
- Keep FAV out of the positive contribution list, title logic, and abstract
  claim.
- Keep the headline centered on grammar-closed verification plus CEV; use the
  factor results only as a boundary/limitations study.

Modernization Opportunities:
- None are evidence-critical.
- Optional presentation upgrades: pooled paired uncertainty summaries, one
  compact support-hole localization figure, and one explicit “validated method
  vs bounded negative branch” diagram.

Drift Warning:
- Do not reintroduce FAV rescue language, Cross-Domain rescue runs, or any
  “future tuned factor selector” into the main method story.
- Do not inflate the Cross-Website holistic verifier result into a claim that
  grammar closure itself transfers cross-domain.
- Do not let CEV drift from “cost controller” into a stronger claim than the
  evidence supports.

Single highest-risk empirical assumption:
- That the fixed ten-action legal grammar captures a sufficiently important
  fraction of real missing-support failures in mobile GUI benchmarks beyond the
  current cached suite, so the measured gains are not overly concentrated in
  these benchmark protocols.

Strict recommendation:
- Freeze VERA-v5 grammar-closed counterfactual verification + shared verifier +
  CEV as the paper method.
- Present FAV only as a preregistered negative boundary study showing that
  support creation does not automatically imply shift-stable compositional
  selection.
- Do not do any further factor-selector work for this paper.

Remaining action items:

Evidence-critical:
- None required to preserve the core v5 method claim.

Non-critical but useful if already in flight:
- Finish the corrected official GUI-Odyssey replication unchanged and report
  it as an external robustness replication, not as a prerequisite.
- Convert the existing mobile and Cross-Website results into final paper-ready
  uncertainty/mechanism tables and figures.

Bottom line:

This is now a bounded, credible, method-level ICLR story. The right move is to
stop refining the factor branch, freeze the positive method, and write the
paper around the validated grammar-closure + shared-verification + CEV line.

</details>
