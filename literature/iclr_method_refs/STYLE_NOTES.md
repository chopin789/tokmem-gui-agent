# Writing notes from three high-scoring ICLR papers

The local PDFs were checked before drafting:

| Paper | arXiv | ICLR 2025 decision | Reviewer-score summary |
|---|---|---|---:|
| UGround | 2410.05243 | Oral | 7.75 (8/8/5/10) |
| OS-Atlas | 2410.23218 | Spotlight | 7.50 (6/8/8/8) |
| Scaling LLM Test-Time Compute Optimally | 2408.03314 | Oral | 7.50 (8/6/8/8) |

The decision metadata was checked against the ICLR 2025 OpenReview index. The
PDFs are stored beside this note and exceed the arXiv skill's 10 KB integrity
threshold.

## Shared rhetorical pattern

1. Open with a concrete systems bottleneck, then turn it into one technical
   question. Do not begin with a development diary or a list of experiments.
2. Explain the method through the smallest useful abstraction. UGround uses a
   planner--grounder decomposition; OS-Atlas uses grounding pretraining plus a
   unified action space; the test-time-compute paper uses proposer and verifier.
3. Put the principal result next to the method claim. Quantitative evidence is
   stated directly rather than wrapped in repeated caveats.
4. Use result paragraphs with the order: conclusion, comparison, mechanism.
   Experimental chronology is irrelevant unless it changes the protocol.
5. Reserve qualifications for the boundary they affect. A dedicated discussion
   paragraph is preferable to repeating the same limitation in the abstract,
   introduction, method, and every result subsection.

## Style adopted for this draft

- One claim per paragraph, with the topic sentence carrying that claim.
- Short transitions that expose the argument: proposal support, shared
  verification, mechanism localization, then compute allocation.
- Direct verbs ("adds", "recovers", "reduces") instead of report-style phrases
  such as "we conducted" or "the experiment shows that".
- Main-table-first results. Ablations appear only after the matched comparison.
- No significance inflation and no repeated self-disqualification. Evaluation
  scope is defined once in the protocol and discussed once near the end.

