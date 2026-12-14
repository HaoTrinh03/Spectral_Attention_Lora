# AGENTS.md — Topic 1: Spectral Anatomy of Attention & LoRA

## 1. Scope and project objectives

Source: `Requirement.pdf`, pages 1–3. This document reorganizes the assignment into implementation and verification instructions. Requirements are mandatory unless explicitly identified as optional, suggested, or unresolved.

Research question: **How low-rank is attention really, and how does LoRA exploit that when it is trained by gradient descent?**

- Each group selects one topic; no two groups may work on the same topic.
- Build a working machine-learning system from scratch in NumPy (the artefact).
- Package the system as a verifiable problem set containing at least 20 problems about the system, each with a known correct answer and an automatic checker.
- Demonstrate mathematical understanding, not merely that the system runs.

## 2. Mandatory ground rules

| Area | Requirement |
| --- | --- |
| Numerical libraries | NumPy/SciPy only for the numerical ML implementation. |
| Prohibited libraries | No PyTorch, JAX, TensorFlow, or autograd libraries. |
| Differentiation | Derive and implement every gradient manually. |
| Gradient verification | Verify every gradient using central finite differences in `float64`, with relative error strictly below `1e-6`. |
| Training runtime | One full training run must take at most 30 minutes on a CPU. |
| Checker runtime | Each checker must run in at most 10 seconds. |
| Network | No network dependency for the required system. |
| Data | Use synthetic data generated from a seed, or data bundled with the submission (< 5 MB). |
| Optional bonus | Downloading pretrained weights is permitted only for optional bonus parts. |
| Exact correctness | Include at least one exactly solvable setting with a known closed-form correct answer; compare checker results against it. A decreasing training loss is not a correctness check. |

## 3. Required system features

### 3.1 Self-attention and MLP

- Implement a self-attention layer with 1–4 heads, plus an MLP.
- Train the system on a synthetic task generated from a seed. The source gives copy, sort, or modular addition as alternatives; it does not require all three.
- Implement forward and backward computations and verify gradients under Section 2.

### 3.2 LoRA (Low-Rank Adaptation)

- Apply LoRA to `W_Q` and `W_V`.
- Use the adapted weight formula:

  $$W = W_0 + \frac{\alpha}{r}BA$$

- Use the specified factor shapes:

  $$B \in \mathbb{R}^{d_{\mathrm{out}}\times r},\qquad A \in \mathbb{R}^{r\times d_{\mathrm{in}}}.$$

- Initialize `B` to zero and `A` from a Gaussian distribution.
- Implement and verify LoRA gradients and the initialization behavior in Section 5.
- Support merged and unmerged computations for numerical and FLOP comparisons.
- Obtain full fine-tuning updates `ΔW` for spectral and intrinsic-rank analysis.

### 3.3 Spectral analysis toolkit

The toolkit must support:

- SVD of $W_QW_K^\top$.
- SVD of $W_VW_O$.
- SVD of the full fine-tuning update $\Delta W$.
- Effective-rank analysis.
- Low-rank approximation of the attention matrix $P$.
- Comparison with Nyström or Linformer-style projections.
- Singular-value energy analysis versus the best LoRA rank.

## 4. Common problem-set requirements (R1–R8)

All requirements below apply to the problem set. The minimum problem count is 20, not merely the eight anchor themes in Section 5.

### R1 — Machine-checkable answers

- Every problem must have a closed-form or numerical answer.
- State the tolerance for the answer.
- Nothing is graded by hand.

### R2 — Automatic checker

- Each problem must provide a function with the interface `check(submission, task)`.
- The function must return pass/fail, a score in `[0, 1]`, and per-invariant results.
- The PDF specifies these return contents, but not a particular Python return type or schema.

### R3 — Invariants

- Each problem must declare at least two testable identities or inequalities.
- Examples given in the source: gradient check, positive semidefiniteness (PSD), KL ≥ 0, monotone decrease, and rank bound. Choose invariants appropriate to the problem.

### R4 — Edge cases

- Include at least two adversarial variants per problem.
- At least one must be degenerate, ill-conditioned, or designed to break a reasoning step.
- Cover the topic-specific cases listed in Section 6.

### R5 — Instance generator

- Generate at least 50 instances per problem by changing the seed or inputs.
- Preserve the same solution structure across generated instances.

### R6 — Worked solutions

- Provide a step-by-step reference solution for each problem.
- Every step must name the mathematical fact or rule that justifies it.

### R7 — Discovery log

- Record hypotheses tried, dead ends, and insights.
- Include at least one cross-domain connection between ML and physics or another branch of mathematics.
- See Section 7 for topic-specific connections.

### R8 — Reproducibility

- Provide one command that runs every checker on every instance and writes a results file.
- The required workflow must run without a network dependency and respect the runtime limits in Section 2.

At the minimum required scale, 20 problems × 50 instances implies at least 1,000 problem-instance combinations to check. This is a derived count, not a separate requirement.

## 5. Anchor problems and mathematical correctness criteria

Build at least 20 problems around the following eight anchor themes. The themes and mathematical targets below are taken from page 3 of the source PDF. Apply R1–R8 when developing the problem set.

### 5.1 Rank of the bilinear form

Verify:

$$\operatorname{rank}(W_QW_K^\top) \le d_k.$$

Consequently, for attention logits

$$S = \frac{XW_QW_K^\top X^\top}{\sqrt{d_k}},$$

verify:

$$\operatorname{rank}(S) \le d_k.$$

### 5.2 Rank after softmax

- Define $P=\operatorname{softmax}(S)$, with softmax applied row-wise.
- Demonstrate that $P$ can be full rank even when $S$ is low-rank.
- Construct an explicit example.
- Relate the result to the low-rank bottleneck (Bhojanapalli et al., 2020, as cited in the PDF).

### 5.3 LoRA gradients

For the column-vector formulation

$$h = W_0x+\frac{\alpha}{r}BAx,\qquad g=\frac{\partial L}{\partial h},$$

verify the analytical gradients:

$$\frac{\partial L}{\partial B}=\frac{\alpha}{r}g(Ax)^\top,$$

$$\frac{\partial L}{\partial A}=\frac{\alpha}{r}B^\top gx^\top.$$

Confirm both using finite-difference gradient checks under Section 2.

### 5.4 Initialization with B = 0

At step 0, verify:

$$\Delta W=0,\qquad \frac{\partial L}{\partial A}=0.$$

In general,

$$\frac{\partial L}{\partial B}\ne 0.$$

The source says “in general”; the nonzero gradient is not required for every degenerate choice of inputs or upstream gradient.

### 5.5 Merged versus unmerged LoRA

Verify the identity to `1e-12`:

$$\left(W_0+\frac{\alpha}{r}BA\right)x = W_0x+\frac{\alpha}{r}B(Ax).$$

Count FLOPs for both computation orders. The source does not specify a FLOP-counting convention or the precise error norm for this tolerance.

### 5.6 Attention approximation

For the best rank-$k$ approximation $P_k$, verify the Eckart–Young error:

$$\|P-P_k\|_F=\left(\sum_{i>k}\sigma_i^2\right)^{1/2}.$$

Here $\sigma_i$ are the singular values of $P$ in nonincreasing order.

Compare against Nyström or Linformer-style projections.

### 5.7 Intrinsic rank

- Compute the SVD of $\Delta W$ from full fine-tuning.
- Calculate the captured singular-value energy fraction at rank $r$:

  $$\frac{\sum_{i\le r}\sigma_i^2}{\sum_i\sigma_i^2}.$$

- Compare this energy fraction versus the best LoRA rank.

### 5.8 Alpha/r scaling

Source criterion: “Changing r at fixed α/r leaves the magnitude of the first update unchanged.”

Investigate this criterion experimentally and mathematically. See the verification caveat in Section 11 before treating it as an unconditional invariant.

## 6. Topic-specific adversarial edge cases

| Edge case | Required focus from the PDF |
| --- | --- |
| `d_k = 1` | Rank-1 logits. |
| Nearly one-hot `P` | Degenerate spectrum. |
| $r\ge\operatorname{rank}(\Delta W^*)$ | LoRA equals full fine-tuning (source wording; see Section 11). |
| Missing `α/r` factor | Gradient is off by a constant; the checker must catch this error. |

These topic-specific cases do not replace R4: each problem still needs at least two adversarial variants, at least one meeting the R4 degeneracy/ill-conditioning/reasoning-break criterion.

## 7. Cross-domain hooks

The source provides these connections for the discovery log:

- Attention matrices are row-stochastic, so their spectra relate to Markov-chain theory and Perron–Frobenius theory.
- The singular-value spectrum of $\Delta W$ parallels proper orthogonal decomposition (POD) in mechanics.

R7 requires at least one cross-domain connection; the source does not explicitly require both suggested hooks to be developed.

## 8. Deliverables

- Code repository containing the artefact and problem set.
- Report: 10–15 pages.
- Presentation: 15 minutes.
- Individual questioning: each member must defend their own part.

### 8.1 Required report structure

| Section | Content | Length |
| --- | --- | --- |
| 1 | Motivation and link to the syllabus | 1–2 pages |
| 2 | Mathematical background, with proofs or proof sketches | 2–3 pages |
| 3 | Problem-set design: problems, invariants, edge-case rationale, generator | 3–4 pages |
| 4 | Results: pass rates, difficulty spread, example worked solutions | 2–3 pages |
| 5 | Discovery log | 1–2 pages |
| 6 | Individual contributions | 0.5 page |

Meet the overall 10–15-page requirement in addition to the section guidance.

## 9. Milestones and suggested roles

### Milestones

| Milestone | Scope |
| --- | --- |
| M1 | Attention + backpropagation + gradient check |
| M2 | LoRA + SVD toolkit + generator |
| Freeze | Intrinsic-rank experiments |

### Suggested roles (not mandatory assignments)

- Forward/backward implementation.
- LoRA and training.
- Spectral analysis.
- Checkers and generator.

## 10. Acceptance checklist

Use this checklist to review the requirements above. Do not claim completion without evidence.

- [ ] Working NumPy/SciPy-only system with self-attention (1–4 heads) and MLP.
- [ ] Seed-generated synthetic training task.
- [ ] LoRA on `W_Q` and `W_V` with correct scaling, shapes, and initialization.
- [ ] All gradients handwritten and verified with central differences in `float64`, relative error < `1e-6`.
- [ ] CPU training runtime ≤ 30 minutes per full run.
- [ ] Each checker runtime ≤ 10 seconds.
- [ ] No network dependency; bundled data, if used, < 5 MB.
- [ ] At least one closed-form exactly solvable case checked against its known solution.
- [ ] Required spectral toolkit and all eight anchor themes addressed.
- [ ] Merged/unmerged numerical equivalence verified to `1e-12` and FLOPs counted.
- [ ] At least 20 machine-checkable problems, with answers and stated tolerances.
- [ ] Each problem has `check(submission, task)` returning pass/fail, a score in `[0, 1]`, and per-invariant results.
- [ ] Each problem declares at least two testable invariants.
- [ ] Each problem has at least two adversarial variants, including at least one qualifying difficult case under R4.
- [ ] All four topic-specific edge cases covered.
- [ ] Missing LoRA scaling factor is detected by a checker.
- [ ] At least 50 generated instances per problem with the same solution structure.
- [ ] Every problem has a justified step-by-step worked solution.
- [ ] Discovery log records hypotheses, dead ends, insights, and at least one cross-domain connection.
- [ ] One command runs every checker on every instance and writes a results file.
- [ ] Code repository, 10–15-page report, and 15-minute presentation prepared.
- [ ] Each member is prepared to defend their own contribution.

## 11. Source ambiguities and implementation decisions (agent guidance, not additional PDF requirements)

Preserve the source's requirements, but do not invent unspecified parameters or encode mathematically unjustified assertions into checkers.

- **Scaling claim (Section 5.8):** holding `α/r` fixed does not by itself guarantee the same first-update norm across ranks. For example, under vanilla gradient descent at `B = 0`, the induced weight update depends on `AᵀA`, which may vary with rank and Gaussian initialization. Establish the intended initialization normalization, update definition, norm, and comparison conditions before asserting equality. Preserve and investigate the source claim; flag discrepancies rather than forcing tests to pass.
- **Rank sufficiency (Section 6):** if `r ≥ rank(ΔW*)` and `α/r` is nonzero, LoRA can represent the target update. Equal representational capacity for that target does not guarantee identical training trajectories or convergence. Clarify the intended meaning of equality for the checker.
- **Matrix conventions:** the source uses a row-vector/batched convention in the attention bilinear expression and a column-vector convention for the LoRA gradient example. Document and reconcile the chosen storage orientation and transposes consistently.
- **Numerical definitions:** the PDF does not fix finite-difference step size, relative-error denominator, numerical rank threshold, effective-rank definition, merged/unmerged error norm, or FLOP-counting convention. Define and document the selected conventions; retain all explicit source tolerances.
- **Architecture/training choices:** the exact synthetic task, sequence length, dimensions, MLP activation, loss, optimizer, learning rate, training schedule, LoRA ranks and alpha values, and Gaussian variance are not specified. Choose and document them as implementation decisions, not source mandates.
- **Repository and checker format:** the source does not prescribe a directory structure, Python version, exact dependency versions, checker output schema, runner command name, results filename/format, or an allocation of the 20 problems across the eight themes. Choose these consistently with R1–R8; do not label them as instructor requirements.
- **Milestones:** dates and individual assignments are not provided in the PDF.

## 12. Source traceability

| Source location | Extracted content |
| --- | --- |
| PDF page 1 | Project objectives and ground rules |
| PDF page 2 | R1–R8, deliverables, report structure |
| PDF page 3 | Topic 1 system features, eight anchor themes, formulas, edge cases, cross-domain hooks, milestones, suggested roles |

