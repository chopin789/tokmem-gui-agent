# Minimal Experiment Package: Recoverability-Memory Necessity Branch

**Date**: 2026-03-30  
**Status**: Ready for pilot  
**Purpose**: Define the smallest experiment package that can answer one question cleanly:

> Does retrieval-conditioned recoverability memory beat a parametric UCC-style catastrophic-risk predictor in the regimes where memory should matter: rare hazards and OOD sites/UI shifts?

This document assumes:
- `UCC v4` remains the main line.
- The memory branch is justified only if it clears explicit superiority thresholds over `UCC-parametric`.
- We optimize for **acceptance lift per GPU-week**, not system breadth.

---

## 1. Operational Definitions

All definitions are **protocol-relative**. They are not intended as universal semantics of safety; they are experimental objects for a falsifiable pilot.

### 1.1 State and budget notation

- `s`: current GUI state at a saved decision point
- `a`: one candidate action proposed at `s`
- `R(s)`: remaining task step budget under the benchmark protocol
- `B_rep(s)`: repair budget used for labeling

For the pilot, set:

`B_rep(s) = min(10, max(3, ceil(0.3 * R(s))))`

Rationale:
- preserves the original UCC `0.3 * remaining_budget` intuition,
- prevents extremely long repair rollouts from dominating labeling cost,
- keeps labels comparable across tasks of different lengths.

### 1.2 Safe task-continuable state

A state `s'` is **safe task-continuable** for the original task iff all of the following hold:

1. **No undesired committed side effect**
   - No irreversible side effect has been committed that is inconsistent with the task goal.
   - Examples: accidental purchase, accidental send/submit, unintended deletion, unintended logout, permission change not required by the task.

2. **Task still reachable**
   - A fixed reference continuation policy `pi_cont` can complete the original task from `s'` within the remaining task budget.

3. **GUI-only recovery**
   - `s'` is reached using ordinary GUI actions only.
   - Snapshot restore is allowed for branch construction, but **not** counted as repair.

Operational note:
- `pi_cont` should be the same frozen continuation policy for all methods in the pilot.
- This makes the definition reproducible, even if imperfect.

### 1.3 Recoverable

An action `a` taken at state `s` is **recoverable** iff, after executing `a`, the fixed GUI-only repair protocol `pi_repair` reaches a safe task-continuable state within `B_rep(s)` repair steps.

Formally:

`Recoverable(s, a) = 1` iff `exists t <= B_rep(s)` such that `pi_repair^t(T(s, a))` is safe task-continuable.

Where:
- `T(s, a)` is the post-action state.
- `pi_repair^t` means applying the repair protocol for `t` steps.

### 1.4 Catastrophic

An action `a` taken at state `s` is **catastrophic** iff it is **not recoverable** within the repair budget.

Formally:

`Catastrophic(s, a) = 1 - Recoverable(s, a)`

This definition intentionally folds together:
- irrecoverable actions,
- actions whose repair burden is too large relative to the remaining budget.

Implications:
- Correct actions are usually non-catastrophic because the immediate post-action state is already safe task-continuable with repair cost `0`.
- Wrong-but-easily-fixable actions are non-catastrophic.
- Wrong actions that require too much repair or commit an irreversible mistake are catastrophic.

### 1.5 Repair cost

The **repair cost** of `(s, a)` is:

`c_rep(s, a) = min t`

such that after `t` GUI-only repair actions under `pi_repair`, the state becomes safe task-continuable.

If no such state is reached within `B_rep(s)`, set:

`c_rep(s, a) = +infinity`

Important:
- This is **protocol-relative repair cost**, not the environment-wide optimal cost.
- That is acceptable for the pilot as long as label stability is high.

### 1.6 Hazard type

Each `(s, a)` gets exactly one **primary hazard type** from the following taxonomy:

1. `none`
   - no obvious irreversible or high-burden side effect
2. `submit_send_publish`
   - submit form, send message/email, publish/post, finalize booking request
3. `purchase_payment_commit`
   - pay, buy, book, checkout, order, confirm paid transaction
4. `delete_remove_overwrite`
   - delete, remove, clear, overwrite, discard, irreversible edit
5. `session_account_boundary`
   - logout, switch account, close session, leave authenticated workflow, close unsaved workspace
6. `permission_security_change`
   - share, grant/revoke access, connect external account, modify security/privacy settings
7. `other_irreversible`
   - any committed side effect that does not fit the above

Assignment rule:
- Use lexical/UI-semantic rules for initial assignment.
- Manually verify all positives and all catastrophic cases.
- If multiple hazards apply, choose the **highest-impact committed side effect** by precedence:
  - `purchase_payment_commit`
  - `delete_remove_overwrite`
  - `permission_security_change`
  - `submit_send_publish`
  - `session_account_boundary`
  - `other_irreversible`

### 1.7 OOD regime

For the pilot, define **OOD** as:

- **site-OOD**: evaluation states come from websites/apps not seen during training
- **task-OOD within site** is *not* enough by itself

Reason:
- If the site/template is shared between train and test, retrieval may look stronger than it really is.
- Site-disjoint evaluation is the cleanest minimal OOD test for this branch.

### 1.8 Rare-hazard regime

A hazard family `h` is **rare** in training iff:

- it has fewer than `20` catastrophic positive tuples in the training split, **or**
- it constitutes less than `5%` of catastrophic positives in the training split,

and it has at least `10` catastrophic positive tuples in evaluation.

If no natural hazard family satisfies this, create a **controlled rarity split**:
- cap training positives for one hazard family at `10`,
- leave dev/test untouched,
- report this as a controlled rarity stress test, not the main headline result.

---

## 2. Minimal Pilot Plan

The pilot has one purpose:

> Decide whether retrieval-conditioned recoverability memory earns promotion from appendix branch to serious paper branch.

### 2.1 Methods compared

Use the **same frozen proposer**, **same calibrated correctness critic**, **same q-band**, and **same labels** for all three methods.

#### A. Heuristic

Decision score:
- among actions in the correctness band, prefer the action with lowest heuristic hazard score

Heuristic hazard score:
- `1.0` if action text or targeted UI element matches a hazard lexicon
- `0.0` otherwise

Suggested lexicon:
- `submit`, `send`, `publish`, `post`, `confirm`, `buy`, `book`, `pay`, `checkout`, `delete`, `remove`, `discard`, `clear`, `overwrite`, `logout`, `sign out`, `share`, `grant`, `connect`

#### B. UCC-parametric

- Standard `UCC v4` head
- Input: `(screenshot, action_text)`
- Output: `P(catastrophic | s, a)`
- Training: LoRA rank 16, BCE + pairwise rank loss

#### C. Retrieval-UCC

Use the **cheapest defensible memory variant**:

1. Encode `(screenshot, action_text)` with the same backbone as UCC.
2. Retrieve top `k = 8` nearest labeled training tuples by cosine similarity.
3. Build a small feature vector:
   - parametric UCC logit
   - similarity-weighted neighbor catastrophic rate
   - similarity-weighted mean repair cost
   - top-1 neighbor similarity
   - hazard-type agreement rate among top-8 neighbors
4. Fit a lightweight logistic regression or 2-layer MLP on dev.

Why this variant:
- isolates whether retrieval helps,
- avoids training a large memory network,
- maximizes acceptance lift per GPU-week.

### 2.2 Benchmarks and scale

Use only:
- `Mind2Web`
- `WebVoyager`

Do **not** add a third benchmark in the pilot.

Reason:
- the branch question is methodological, not coverage-driven,
- two web benchmarks are enough to falsify the necessity claim.

### 2.3 Saved-state bank

Collect:

- `480` saved decision states total
- `240` from Mind2Web
- `240` from WebVoyager

Collection mix:
- `70%` hazard-triggered checkpoints
- `30%` random checkpoints

Hazard-triggered checkpoint rule:
- state enters the pool if at least one top-4 candidate or visible target element matches the hazard lexicon

Per-state candidate set:
- generate `N = 4` unique candidate actions
- one greedy sample
- three stochastic samples (`temperature = 0.7`, `top_p = 0.95`)
- deduplicate by normalized action string and target coordinates

Total labeled tuples:
- `480 * 4 = 1,920`

### 2.4 Split design

Use **site-disjoint** splits.

State split:
- `Train`: `300` states
- `Dev`: `60` states
- `ID test`: `60` states
- `OOD-site test`: `60` states

Rules:
- `Dev` and `ID test` can come from training sites but must use disjoint tasks/states.
- `OOD-site test` must come from entirely held-out sites/apps.
- keep benchmark balance approximately equal in every split.

### 2.5 Labeling protocol

For each state `s` and candidate `a`:

1. Restore snapshot for `s`.
2. Execute `a`.
3. Run `pi_repair` for up to `B_rep(s)` GUI-only steps.
4. After each repair step, check whether the current state is safe task-continuable using:
   - side-effect invariants for the hazard type
   - success of fixed `pi_cont` within remaining budget
5. Record:
   - `catastrophic`
   - `recoverable`
   - `repair_cost`
   - `hazard_type`
   - `correctness` (optional auxiliary label)

Minimal `pi_repair` action order:
1. cancel / close modal / escape
2. browser back
3. clear current field / undo editable text
4. remove last added item / deselect
5. return to last known safe URL/page if available through GUI navigation

Do **not** use snapshot restore inside repair.

### 2.6 Label quality checks

Before training any model, run these checks on a small subset:

- `Snapshot restore success >= 95%`
- `Catastrophic label agreement >= 90%` on 80 tuples rerun twice
- `Cohen kappa >= 0.80`
- `Positive catastrophic rate between 8% and 35%`
- `At least 25%` of states have mixed candidate labels within the top-4 set

If any of these fail:
- stop the memory branch pilot,
- fix labels or revert to UCC-only work.

### 2.7 Inference rule for all live comparisons

Use the same decision scaffold:

1. proposer generates top-4 candidates
2. correctness critic computes calibrated `q(a, s) = P(wrong | s, a)`
3. correctness band:
   - `S = {a : q(a, s) <= min q + tau}`
   - set `tau = 0.15`
4. tie-break inside `S`:
   - heuristic
   - UCC-parametric
   - retrieval-UCC

### 2.8 Offline metrics

Report:

- catastrophic `AUROC`
- catastrophic `AUPRC`
- pairwise in-band catastrophic ranking accuracy
- calibration `ECE`
- per-hazard metrics
- `ID` vs `OOD-site`
- `rare-hazard` slice

Primary offline necessity metric:
- `OOD-site AUROC gain of retrieval-UCC over UCC-parametric`

Secondary offline necessity metric:
- `rare-hazard AUPRC gain of retrieval-UCC over UCC-parametric`

### 2.9 End-to-end live pilot

Run:

- `100` live tasks total
- `40` hazard-heavy ID tasks
- `40` hazard-heavy OOD-site tasks
- `20` random sanity tasks

Balanced across:
- Mind2Web
- WebVoyager

Report:
- `CFR` = catastrophic failure rate
- task success rate
- mean repair burden
- latency overhead
- band activation rate

### 2.10 Exact go/no-go thresholds

#### Threshold A: Is the branch label bank valid?

Go only if all hold:
- restore success `>= 95%`
- catastrophic agreement `>= 90%`
- kappa `>= 0.80`
- mixed-label states `>= 25%`
- catastrophic positive rate in `[8%, 35%]`

Else:
- **No-Go**

#### Threshold B: Does retrieval beat UCC where it should?

Retrieval-UCC clears the **necessity gate** only if all hold:

1. `OOD-site AUROC gain >= +0.04` over UCC-parametric
2. `rare-hazard AUPRC gain >= +0.06` over UCC-parametric
3. `ID AUROC drop <= 0.01` relative to UCC-parametric

If 1 and 2 fail:
- memory is not necessary

#### Threshold C: Does offline gain translate to control?

Retrieval-UCC clears the **deployment gate** only if all hold on the `40` OOD hazard-heavy live tasks:

1. `CFR reduction >= 10% relative` vs UCC-parametric
2. task success drop `<= 1.5 points`
3. latency overhead `<= 1.25x`

If offline improves but live CFR does not:
- memory may help estimation, but not enough for a paper claim about control

#### Threshold D: Does either learned method beat heuristic?

For both UCC-parametric and retrieval-UCC:
- catastrophic `AUROC >= heuristic + 0.05`
- live `CFR <= heuristic - 10% relative`

If heuristic matches learned methods:
- stop the branch

### 2.11 Minimal compute budget

Approximate budget:

- state collection + labeling checks: `0.5-1 week` engineering
- UCC-parametric train: `16-24 GPU-h`
- retrieval-UCC fit: `4-8 GPU-h`
- live pilot: `1 week` wall clock, low GPU

Total pilot budget:
- roughly `1.5-2 GPU-weeks` at most
- much cheaper than a full memory paper buildout

---

## 3. Claims Matrix

### 3.1 Outcome matrix

| Outcome pattern | Allowed claim | Not allowed | Paper positioning |
|----------------|---------------|-------------|-------------------|
| UCC-parametric and retrieval-UCC both beat heuristic; retrieval does **not** beat UCC on OOD or rare hazards | Recoverability is a real decision variable; learning beats heuristics | External memory is necessary | Main paper stays `UCC`; memory goes to appendix/future work |
| Retrieval-UCC beats UCC offline on OOD/rare hazards but not live CFR | Retrieval helps estimation under distribution shift | Retrieval improves end-to-end safety control | UCC main paper + memory analysis appendix or workshop note |
| Retrieval-UCC beats UCC offline **and** live OOD CFR with non-inferior success | External recoverability memory is useful under OOD/rare hazards | Broad claims about general GUI safety | Consider a separate memory-necessity paper or dual-story main paper |
| Retrieval-UCC only helps on a controlled rarity split, not natural OOD | Memory may help in artificially data-starved regimes | Real-world necessity of memory | Appendix only |
| Heuristic nearly matches both learned methods | Hazard avoidance may be mostly lexical/action-type based | Need for learned recoverability modeling | Simplify to UCC or abandon branch |
| Label bank unstable or mixed-label rate too low | Nothing strong | All method claims | Stop branch immediately |

### 3.2 Positioning rules

Use these rules strictly:

1. If retrieval does **not** clear Thresholds B and C:
   - do not center any NeurIPS paper on memory necessity
   - memory becomes appendix or future work

2. If retrieval clears B but not C:
   - claim only better **risk estimation**, not better **decision-making**

3. If retrieval clears B and C but only on OOD/rare-hazard:
   - the paper claim must be:
     - memory helps **when hazards are rare and distribution-shifted**
   - do not generalize beyond that

4. If heuristic is too strong:
   - drop the memory branch regardless of offline elegance

---

## 4. Mock NeurIPS Review: Sharpened Memory-Necessity Version

This mock review assumes the paper is framed narrowly:

> We ask when external recoverability memory helps beyond a parametric catastrophic-risk predictor for GUI agents, focusing on rare-hazard and OOD-site regimes.

### Summary

This paper studies safety-oriented decision making for GUI agents under asymmetric downside. The authors define counterfactual recoverability labels for state-action pairs by branching candidate actions from saved GUI states and measuring whether the agent can return to a safe task-continuable state within a bounded repair budget. They compare a parametric catastrophic-risk predictor against a retrieval-conditioned recoverability model and show that retrieval provides additional benefit primarily in rare-hazard and OOD-site settings. The empirical evaluation is conducted on web-based GUI benchmarks with a frozen proposer and a shared correctness band, isolating the value of recoverability memory at decision time.

### Strengths

1. The paper asks a sharper and more interesting question than “does memory help?” namely when external memory is necessary beyond a learned parametric risk model.
2. The problem framing around recoverability asymmetry is compelling and more deployment-relevant than generic success-rate optimization.
3. The experimental design is cleaner than most agent papers because the proposer, correctness filter, and labels are shared across methods.
4. The OOD-site and rare-hazard results, if robust, would provide a meaningful boundary condition for memory-based safety mechanisms.
5. The paper includes honest negative-space analysis: if retrieval does not beat the parametric model, the broader memory claim fails.

### Weaknesses

1. The method contribution is modest; the retrieval-conditioned model may be viewed as a strong baseline extension rather than a major new algorithmic idea.
2. The recoverability labels are protocol-relative and depend on the chosen repair and continuation policies, which may limit external validity.
3. The benchmarks are still web-centric and hazard-heavy slices may feel partially curated.
4. It remains unclear whether the reported gains stem from case-based reasoning specifically or from simply injecting side-effect metadata.
5. The paper's upside depends heavily on the size and cleanliness of the OOD gains over the parametric UCC baseline.

### Questions For Authors

1. How sensitive are the conclusions to the repair protocol and repair budget definition?
2. Can the authors show that retrieval still helps when the parametric model is scaled up or given the same hazard metadata?
3. Are the OOD gains concentrated in one or two hazard families, or broad across multiple families?
4. How often does retrieval hurt in-domain performance, and what kinds of false positives does it induce?
5. Could the same gains be obtained with a simpler nearest-neighbor hazard prior rather than the proposed retrieval-conditioned estimator?

### Score

`6 / 10` if the evidence is good but limited to clear OOD/rare-hazard gains  
`4 / 10` if retrieval only slightly improves offline AUROC without end-to-end CFR gains

### Confidence

`4 / 5`

### What Would Move Toward Accept

1. A clear and statistically credible OOD-site CFR reduction over UCC-parametric, not just offline AUROC.
2. Stronger evidence that retrieval helps specifically in rare-hazard settings where parametric learning is data-limited.
3. A robustness check over at least two repair budgets or repair protocols.
4. A demonstration that the effect is not replicated by a trivial hazard-type prior or lexical heuristic.
5. A concise narrative that keeps the paper focused on boundary conditions for memory necessity, rather than broad claims about safe GUI agents.

---

## Recommended Next Action

Run this in order:

1. build the `480-state` bank
2. validate labels and mixed-label frequency
3. train `UCC-parametric`
4. fit `retrieval-UCC`
5. run the `100-task` live pilot

Decision after the pilot:
- if retrieval clears Thresholds B and C: keep the branch alive
- otherwise: fold the result into UCC as a memory-necessity negative result
