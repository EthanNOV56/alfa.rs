# `alfars-mine` Deterministic GP Evolution, Pairwise Numeric Deduplication, Canonical Fingerprinting, Zeroized Credential/CAS Protocols & Pure-Python Oracle

> Layer: **L3 Business / Expression Mining Plane (`alfars-mine`, Depth-0 L3 Leaf · 100% Legacy-Free)** · Governing ADR: [ADR-019](../../../decisions/ADR-019-l3-expression-mining-plane-decomposition.md) · Architecture: [alfars-mine.md](../../../architecture/modules/l3/alfars-mine.md) · Upstream L2 Expr: [dag-cse-and-warmup.md](../../l2/alfars-expr/dag-cse-and-warmup.md) · Upstream L2 Diag: [stats-ic-hac-and-quantile.md](../../l2/alfars-diag/stats-ic-hac-and-quantile.md) · Upstream L1 Persistence: [secure-fs-and-atomic-durability.md](../../l1/alfars-persistence/secure-fs-and-atomic-durability.md) & [checkpoint-snapshot-and-cas-sweep.md](../../l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) · Upstream L0a Codec: [bounded-codec.md](../../l0/alfars-core/bounded-codec.md)

This document specifies the exact mathematical recurrences, explicit-stack AST surgery, causal panel fitness evaluation, pairwise numeric similarity clustering, canonical SHA-256 request/record framing, overflow-safe peak-memory preflight, zeroized credential and 3-state CAS provider checkpointing protocols, and independent stdlib-only pure-Python reference oracle for `crates/alfars-mine`:

1. **Section 1 (`gp` + `grammar`)**: Exact 64-bit `xorshift64*` recurrence and non-zero seed guard, domain-separated GP seed derivation (`"alfars.mine-gp-seed\0"` via L0a `Sha256Sink` with bit-for-bit `sha2` parity proof), budget partition (`gp_execution_decl`), explicit-stack ramped half-and-half generation under `MAX_PROGRAM_{DEPTH, NODES, EDGES}`, unified checked-grammar operator/field closure, and atomic-`Let` subtree crossover and 3-mode mutation.
2. **Section 2 (`search` + `evaluator`)**: Single deduplicated `finalize_candidates` pipeline (collapsing the 125-line `run_gp_search` vs. `finalize_drafts` copy-paste), bounded FIFO `PanelCache`, strictly causal one-session lag (`lag_factor_panel_once`) and cross-sectional `alfars_diag::rank_ic` scoring, canonical string deduplication + lexicographically ordered pairwise `|pearson_corr_opt| >= 0.95` clustering, deterministic top-$K$ validation shortlisting, confidence tiering (`none` / `medium` / `high`), and deterministic recommendation source-expression resolution.
3. **Section 3 (`records` + `hash` + `distributed`)**: Complete domain-separated SHA-256 framing table across `MineRunRequest`, `MineRunRecord`, `DistributedMineDiscoveryPayload`, and external LLM v1/v2 records, checked `u64` evaluation accounting (closing `run.rs:844`), clean core `PortableMiningPhase`, and cap-invariant `mine_task_allocation_plan` peak-byte accounting.
4. **Section 4 (`external` + `llm` + `provider`)**: L1 `SecretBytes` zeroization boundary (closing the un-zeroized `llm::Secret` and `"Bearer "` header leak), L1 `read_secret_bytes` `.env` security protocol (closing raw `std::fs::File::open` at `provider.rs:513`), non-redirect/non-retry HTTPS client + bounded `cap + 1` body reading, and the 3-state CAS checkpoint state machine (`Running` $\to$ `Received` $\to$ `Completed`) with idempotent replay and fail-closed reconciliation.
5. **Section 5 (Oracle)**: Independent stdlib-only pure-Python reference oracle (`py-alfars/tests/oracles/mining_gp_oracle.py`) covering 5 verification families and exact acceptance tolerances.
6. **Section 6**: Time, auxiliary space, and I/O/network complexity summary table.

> **L3 Depth-0 Mining Leaf Boundary**: Every algorithm below generates, validates, evaluates, deduplicates, fingerprints, or checkpoints mining candidates downward over L0, clean core L1, and clean core L2. None writes to warehouse factor catalogs (`alfars-warehouse`), emits governance audit ledgers (`alfars-audit`), schedules `AlfarsLab` task graphs (`alfars-lab`), executes CUDA kernels (`alfars-executor`), or calls raw `sha2`/`zeroize`/`chrono` primitives directly.

---

## 1. Deterministic `xorshift64*` GP Evolution & AST Surgery (`gp` + `grammar`)

### 1.1 Exact 64-Bit `xorshift64*` Recurrence & Non-Zero Seed Guard

All stochastic choices in `alfars_mine::gp` draw exclusively from the deterministic 64-bit `xorshift64*` generator (`crates/alfars-mine/src/gp.rs:73–80`, bit-identical to L2 `alfars_diag::quantile::xorshift64`):

$$
\begin{aligned}
x_0 &= \begin{cases} s_k & \text{if } s_k \neq 0 \\ \texttt{0x9E37\_79B9\_7F4A\_7C15} & \text{if } s_k = 0 \end{cases} \\
x_1 &= x_0 \oplus (x_0 \gg 12) \\
x_2 &= x_1 \oplus \big((x_1 \ll 25) \bmod 2^{64}\big) \\
s_{k+1} = x_3 &= x_2 \oplus (x_2 \gg 27) \\
y_k &= \big(x_3 \cdot \texttt{0x2545\_F491\_4F6C\_DD1D}\big) \bmod 2^{64}
\end{aligned}
$$

- **Exact Shift & Multiplier Constants**:
  - Logical shifts: **$(a, b, c) = (12, 25, 27)$** (unsigned right, left, right on `u64`).
  - Output scrambling multiplier: **$M = \texttt{0x2545\_F491\_4F6C\_DD1D} = 2{,}685{,}821{,}657{,}736{,}338{,}717_{10}$** (odd mod $2^{64}$, hence bijective on $\mathbb{Z}/2^{64}\mathbb{Z}$).
  - Fallback constant for zero state: **$C_{\varphi} = \texttt{0x9E37\_79B9\_7F4A\_7C15} = \lfloor 2^{64} / \varphi \rfloor$** (matching `alfars-diag/src/quantile.rs:646–647`).
- **Algebraic Proof of Non-Zero Invariance**:
  - The $\mathbb{F}_2$-linear transition $T(x) = (I \oplus R^{27})(I \oplus L^{25})(I \oplus R^{12})x$ is a bijection on $\mathbb{F}_2^{64}$ whose sole fixed point is $0$, forming a single cycle of maximal period $2^{64} - 1$ over $\mathbb{F}_2^{64} \setminus \{0\}$.
  - Without a zero guard (baseline `gp.rs:74, 150`), initializing with `seed == 0` traps $s_k = y_k = 0$ for every draw, collapsing grow-tree termination `(0 % 100) < 25`, operator/terminal indexing `0`, crossover path selection `0`, and mutation mode `0`.
  - Guarding $x_0 = C_{\varphi}$ whenever $s_k = 0$ preserves **bit-exact parity** for every non-zero seed ($\forall s_0 \in \{1, \dots, 2^{64}-1\}$) while guaranteeing $s_k \neq 0$ for all $k \ge 1$ by bijectivity of $T$.
- **Derived Uniform Primitives**:
  - Discrete index in $[0, m)$: `(xorshift64(&mut rng) as usize) % m` (requires $m \ge 1$).
  - Unit probability draw (`next_prob`, `gp.rs:429–431`):
    $$u_k = \frac{y_k \bmod 10{,}001}{10{,}000.0} \in \{0.0000, 0.0001, \dots, 1.0000\} \subset [0.0, 1.0]$$
    *(Note: denominator is `10_000.0` while modulus is `10_001`, so $u_k$ spans the closed grid $[0, 1]$ and comparisons are strict `< rate`.)*

### 1.2 Domain-Separated GP Seed Derivation (`"alfars.mine-gp-seed\0"`) & `Sha256Sink` Parity

Absorbed in ADR-019 Stage 2 from three identical copies in `crates/alfars-lab/src/scheduler.rs:2324–2335, 2611–2622, 2990–3001` into `alfars_mine::records::derive_gp_seed`:

Given `(request_fingerprint, train_fingerprint, validation_fingerprint, cutoff_micros, generation)`:

1. Encode the 5-tuple as compact JSON (`serde_json`, zero whitespace):
   $$B = \operatorname{utf8}\!\Big(\texttt{["}r\texttt{","}t\texttt{","}v\texttt{",}\text{cutoff\_micros}\texttt{,}\text{generation}\texttt{]}\Big)$$
2. Stream the length-prefixed domain-separated byte sequence into L0a `alfars_core::codec::canonical_json::Sha256Sink`:
   $$S = \underbrace{\texttt{b"alfars.mine-gp-seed\textbackslash 0"}}_{20\text{ bytes}} \;\|\; \underbrace{\operatorname{be64}\big(|B|\big)}_{8\text{ bytes}} \;\|\; B$$
3. Finalize `(_, digest) = sink.finish()` (`[u8; 32]`) and extract the leading 64-bit big-endian integer:
   $$\texttt{seed} = \operatorname{u64::from\_be\_bytes}\big(\text{digest}[0..8]\big) = \operatorname{u64::from\_str\_radix}\big(\operatorname{Sha256Hex::from\_bytes}(\text{digest})[0..16],\; 16\big)$$

**Proposition (Bit-for-Bit Parity Between L0a `Sha256Sink` and `sha2::Sha256`)**:
For any domain tag $D$ and payload $B$ with $|D| + 8 + |B| \le 2^{64} - 1$, streaming $(D, \operatorname{be64}(|B|), B)$ through `Sha256Sink` and encoding with `Sha256Hex::<()>::from_bytes` produces the **exact same 32-byte digest and 64-char lowercase ASCII hex string** as `sha2::Sha256` (`crates/alfars-mine/src/run.rs:1131–1137`, `distributed.rs:14–21`, `scheduler.rs:1779–1787`).

*Proof*: `Sha256Sink::new()` (`crates/alfars-core/src/codec/canonical_json.rs:140–145`) wraps `sha2::Sha256::new()` with FIPS 180-4 IV $H^{(0)}$; each `Write::write` call checks `u64` byte-count overflow and invokes `self.hasher.update(buffer)` verbatim; by Merkle–Damgård streaming associativity, sequential absorption of $(D, \operatorname{be64}(|B|), B)$ yields the identical compression state before `finalize()`, and `Sha256Hex::from_bytes` (`crates/alfars-core/src/ids/digest.rs:85–96`) emits `b"0123456789abcdef"` nibble pairs identical to `format!("{:x}", ...)`. For the derived seed, the first 16 hex nibbles decode directly to `digest[0..8]` in big-endian byte order with 0 bitwise difference. $\blacksquare$

### 1.3 Budget Partition (`gp_execution_decl`) & Constructor Admission

Given a validated `MineRunRequest` (`6 <= request.budget <= 4096`) and `seed: u64`, `gp_execution_decl` (`crates/alfars-mine/src/execution.rs:469–494`) deterministically partitions the evaluation budget:

$$
P = \min\!\left(50,\; \left\lfloor \frac{\texttt{budget}}{2} \right\rfloor\right), \qquad
G = \max\!\left(1,\; \left\lfloor \frac{\texttt{budget} - P}{P} \right\rfloor\right), \qquad
E = \min(2,\; P - 1)
$$

- **Reject if $P < 2$** (`MineError::BudgetExceeded`).
- **Exact Budget Conservation Proof**: Train search evaluates at most $P \cdot G$ individuals and validation shortlists at most $P$ distinct representatives; since $G \ge 1$ and $P \cdot G \le \texttt{budget} - P$ (for $\texttt{budget} \ge 2P \ge 4$), total evaluations satisfy:
  $$\texttt{train\_evaluations} + \texttt{validation\_evaluations} \le P \cdot G + P = P(G + 1) \le \texttt{budget}$$
  *(Edge checks: $\texttt{budget} = 6 \implies P = 3, G = 1, P(G+1) = 6$; $\texttt{budget} = 20 \implies P = 10, G = 1, P(G+1) = 20$; $\texttt{budget} = 150 \implies P = 50, G = 2, P(G+1) = 150$; $\texttt{budget} = 4096 \implies P = 50, G = 80, P(G+1) = 4050 \le 4096$.)*
- **Fixed GP Hyperparameters in `MineGpExecutionDecl`**:
  - `algorithm = "alfars-gp-deterministic"`, `max_depth = 6`, `tournament_size = 3`, `elitism = E`, `crossover_rate = 0.8`, `mutation_rate = 0.2`, `stall_generations = 5`, `operators = request.operators`, `terminals = request.fields`, `seed`.
- **Pre-Search Buffer Cap (`execution.rs:53–60`)**: Checked arithmetic guard before constructing `GpSource`:
  $$\text{estimated\_bytes} = (P \cdot G \cdot 4096) + (P \cdot 8192) \le \texttt{request.max\_task\_allocation\_bytes}$$
- **`GpSource::new` Admission Guards (`gp.rs:124–146`)**: Rejects `population_size == 0 || population_size > 64`, `max_depth < 1`, empty `operators` or `terminals`, `tournament_size == 0`, `elitism >= population_size`, `crossover_rate` or `mutation_rate` outside `[0.0, 1.0]` (including `NaN`), or any operator absent from `OperatorRegistry::platform()`.

### 1.4 Explicit-Stack AST Generation, `MAX_PROGRAM_*` Admission & Checked-Grammar Closure

#### Structural AST Limits (L2 `alfars_expr::ast`)

Every constructed, crossed-over, mutated, or external AST is strictly bounded by L2 `alfars_expr::ast` (`crates/alfars-expr/src/ast.rs:12–14`) plus GP/external depth caps:

| Constant | Value | Enforcement Point |
|---|---|---|
| `MAX_PROGRAM_NODES` | `10_000` | Checked before every node allocation in `build_tree`, `Expr::admit()`, and `parse_checked_expression` |
| `MAX_PROGRAM_EDGES` | `40_000` | Checked before every child/parameter edge in `build_tree`, `Expr::admit()`, and `parse_checked_expression` |
| `MAX_PROGRAM_DEPTH` | `10_000` | Checked on `path_depth` and `parameter_depth` in `build_tree` and `Expr::admit()` |
| `config.max_depth` / `MAX_EXPR_DEPTH` | `6` *(default GP & external)* | Enforced in ramped half-and-half, `crossover`, `mutate`, `validate_checked_grammar`, and `classify_candidate` |

#### Explicit-Stack Ramped Half-and-Half Tree Builder (`build_tree`, `gp.rs:168–395`)

1. **Zero-Recursion Work Stack**: Maintains an explicit stack of `Task::{Build { remaining_depth, path_depth, grow }, NextArg { .. }, AppendChild { .. }}` plus operand stack `values: Vec<Expr>` and checked counters `(nodes, edges)`.
2. **Node Expansion Rule**:
   - Check `path_depth <= MAX_PROGRAM_DEPTH` and `nodes = nodes.checked_add(1) <= MAX_PROGRAM_NODES`.
   - Emit terminal `Expr::Column(format!("1d:{field}"))` (drawing `field` uniformly from `config.terminals`) iff:
     $$\texttt{remaining\_depth} \le 1 \;\lor\; \big(\texttt{grow} \;\land\; (\operatorname{xorshift64}(\text{rng}) \bmod 100) < 25\big)$$
   - Otherwise draw `op` uniformly from `config.operators`, inspect `schema_shape(contract) -> Vec<(is_parameter, optional)>`, and iterate argument slots `index = 0..schema.len()`:
     - **Parameter slot (`is_parameter == true`)**: Emit iff `!optional || (xorshift64(&mut rng) % 100) < 80`. Increment `nodes`, `edges`, and verify `path_depth + 1 <= MAX_PROGRAM_DEPTH`. Draw rolling window:
       $$w = 2 + \big(\operatorname{xorshift64}(\text{rng}) \bmod 59\big) \in [2, 60]$$
       pushing `Expr::Literal(Literal::Integer(w as i64))`.
     - **Expression child slot (`is_parameter == false`)**: Increment `edges <= MAX_PROGRAM_EDGES`, push `AppendChild`, and push `Build { remaining_depth: remaining_depth.saturating_sub(1), path_depth: path_depth + 1, grow: true }`.
3. **Post-Build Checked Admission**: Every built tree passes `tree.admit()`, `tree.render_source()`, and `parse_checked_expression(&rendered, registry)` — guaranteeing zero malformed or type-invalid trees can enter the population.
4. **Ramped Half-and-Half Population Initialization (`initial_population`)**:
   - Attempts up to `attempt_limit = population_size.saturating_mul(65).max(1)` trees, deduplicating by `tree.canonical()`:
     - Even `attempt`: `random_full(max_depth)` (`grow_root = false`).
     - Odd `attempt`: `span = max_depth.saturating_sub(1).max(1)`, $d = \min(\texttt{max\_depth},\; 2 + (\operatorname{xorshift64}(\text{rng}) \bmod \text{span}))$, `random_tree(d)` (`grow_root = true`).
   - **Finite-Grammar Liveness Guarantee**: If `pop` is empty after `attempt_limit`, push one `random_terminal()`. While `pop.len() < population_size`, deterministically cycle `pop[pop.len() % unique_len].clone()`. This guarantees termination on finite grammars (e.g., `operators = ["neg"]`, `fields = ["close"]`) while keeping population width fixed and retaining duplicates as `CanonicalDuplicate` evidence downstream.

#### Unified Checked-Grammar Operator & Field Closure (`grammar.rs`)

ADR-019 merges `lib.rs:368–397` (`validate_checked_grammar`) and `llm.rs:632–677` (`classify_candidate`) into one authoritative checker over `CheckedExpr` from `alfars_expr::parse_checked_expression(expr, &OperatorRegistry::platform())`:

| Step | Predicate | Rejection Variant (`MineExternalCandidateRejection`) |
|---|---|---|
| **1. Parse & Type-Check** | `parse_checked_expression(expr, registry)` succeeds (validates syntax, operator registry membership, arity/parameter domain, and `MAX_PROGRAM_{NODES, EDGES, DEPTH}`) | `ParseError` |
| **2. Operator Closure** | $\forall\, \text{op} \in \texttt{tree.operator\_construction\_closure()}: \; \text{op.operator().0} \in \texttt{allowed\_operators}$ *(covers lowered/desugared operators as well as surface calls)* | `OperatorNotAllowed` |
| **3. Base-Field Closure** | $\forall\, f \in \texttt{tree.referenced\_fields()}: \; \texttt{split\_field}(f).\text{base} \in \texttt{allowed\_fields}$ | `FieldNotAllowed` |
| **4. Depth Bound** | `max_depth.is_none_or(|lim| tree.structural().maximum_depth() <= lim)` (`lim = 6` for external & default GP) | `ComplexityLimitExceeded` |
| **5. Canonical Non-Empty** | `!tree.canonical().is_empty()` | `CanonicalizationError` |

### 1.5 Evolutionary Operators, Atomic-`Let` AST Surgery & Stall Termination

1. **Elitism (`evolve`, `gp.rs:400–406`)**: Stable-sort population indices `0..P` descending by `fitness.total_cmp`; copy the top `elitism` individuals unchanged into `next`. Stable sorting breaks fitness ties deterministically in ascending population-index order.
2. **Tournament Selection (`tournament`, `gp.rs:433–442`)**: Sample `tournament_size` indices uniformly with replacement; update `best` strictly when `pop[i].fitness > pop[best].fitness` (strict `>` preserves the earliest winner on equal fitness and ignores `NaN` challengers).
3. **Atomic-`Let` Pre-Order Path Collection (`collect_paths`, `gp.rs:658–684`)**:
   - Iterative pre-order DFS recording child-index paths `Vec<usize>` while tracking visited node pointers (`node as *const Expr as usize`) in `seen: HashSet<usize>` so shared DAG subexpressions expand linearly in unique nodes.
   - **Whole-`Let` Atomicity**: On `Expr::Let { .. }`, record the `Let` node's own path and **do not descend** into its binding or body. Rewriting an internal node inside a `Let` without simultaneously rewiring body references would break binding ownership; treating `Let` as an atomic subtree preserves whole-`Let` crossover/replacement soundness.
4. **Subtree Crossover (`crossover`, `gp.rs:444–470`)**:
   - Triggered when `next_prob() < crossover_rate`.
   - Select uniform paths `pa` in `a.tree` and `pb` in `b.tree`, extract `sa = subtree_at(a, pa)` and `sb = subtree_at(b, pb)`, and reconstruct `c1 = replace(a, pa, sb)` and `c2 = replace(b, pb, sa)` bottom-up via `replace_direct_child`.
   - **Fail-Safe Parent Fallback**: If `depth(&c1) > max_depth || depth(&c2) > max_depth` OR `Individual::from_tree` (`admit()` + `render_source()` + `parse_checked_expression()`) fails on either child (for instance, swapping a column node into an integer parameter slot), discard both children and return `(a.clone(), b.clone())`.
5. **3-Mode Mutation (`mutate`, `gp.rs:472–541`)**:
   - Applied independently to `c1` and `c2` when `next_prob() < mutation_rate`.
   - Choose uniform path `path` in `ind.tree` and draw `mode = xorshift64(&mut rng) % 3`:
     - **Mode `0` — Point Mutation**:
       - `Expr::Call { name, args }`: replace `name` uniformly from `compatible_operator_names` (subset of `config.operators` with identical `schema_shape`: matching arity and per-slot `(is_parameter, optional)`).
       - `Expr::Column(field)`: replace with `1d:{pick}` chosen uniformly from `config.terminals` excluding the current base field name.
     - **Mode `1` — Subtree Mutation**: replace subtree at `path` with `random_tree(max(1, max_depth.saturating_sub(path.len())))`.
     - **Mode `2` — Window Parameter Mutation**: on `Expr::Literal(Literal::Integer(v))`, draw $\Delta = 1 + (\operatorname{xorshift64} \bmod 20) \in [1, 20]$ and $\text{sign} = +1$ if next `xorshift64` is even else $-1$, replacing $v$ with:
       $$v' = \operatorname{clamp}\!\big(v + \text{sign} \cdot \Delta,\; 2,\; 120\big)$$
       *(No-op on non-integer nodes.)*
   - **Atomic Rollback**: If `ind.tree.admit()` or `parse_checked_expression(&ind.tree.render_source(), registry)` fails, revert `*ind = original`.
6. **Stall & Generation-0 Early Termination (`gp.rs:593–609`, `execution.rs:139–141`)**:
   - Insert every generation's `tree.canonical()` into `self.emitted`. If no new canonical string appears, `stall += 1`; otherwise `stall = 0`.
   - Mark `exhausted = true` when `generation >= max_generations` or (`stall_generations > 0 && stall >= stall_generations`).
   - In `run_gp_search`, if generation `0` contains zero candidates with finite `signed_train_rank_ic` and `measured_dates > 0`, immediately break out of the evolution loop without executing subsequent generations or invoking the validation evaluator.

---

## 2. Unified Search Finalization & Pairwise Numeric Equivalence Clustering (`search` + `evaluator`)

### 2.1 Deduplicated `finalize_candidates` Pipeline

Baseline `crates/alfars-mine/src/execution.rs:144–268` duplicated `finalize_drafts` (`execution.rs:339–467`) verbatim across 125 lines. Under ADR-019, `alfars_mine::search` routes both `run_gp_search` and `run_external_search` through a single `finalize_candidates(drafts, similarity, validation, validation_limit)` pipeline:

```mermaid
flowchart TB
    GP["run_gp_search (budget -> P, G; GpSource evolves <= P*G drafts; val_limit = P)"] --> FIN
    EXT["run_external_search (<= budget external drafts evaluated on Train; val_limit = min(min(50, budget/2), budget - train_evals))"] --> FIN

    subgraph FIN["Single Unified search::finalize_candidates Pipeline"]
        S1["Step 1 · Canonical String Dedup (ordinal scan -> first occurrence Distinct, later matches CanonicalDuplicate)"]
        S2["Step 2 · Lexicographic Canonical Sort of Unique Representatives (order-invariant clustering input)"]
        S3["Step 3 · Greedy Pairwise Numeric Clustering (alfars_diag::pearson_corr_opt on lagged Train panel; first rep with |corr| >= 0.95 -> NumericEquivalent)"]
        S4["Step 4 · Top-K Train Shortlist (Distinct & Measured Train IC -> sort desc |train_ic|, asc canonical -> truncate to val_limit)"]
        S5["Step 5 · Out-of-Sample Validation Scoring (evaluate ONLY <= K shortlisted reps; others -> NotSelectedForValidation)"]
        S6["Step 6 · Recommendation Ranking & Confidence Tiering (Distinct & Measured Val IC -> sort desc |val_ic|, asc canonical -> none / medium / high)"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end
```

### 2.2 Causal One-Session Lag, Bounded FIFO `PanelCache` & Cross-Sectional Rank IC (`evaluator`)

`PanelFitnessEvaluator` (`crates/alfars-mine/src/panel.rs`) evaluates every `CheckedExpr` over an immutable `(Panel, returns, market, data_version, optional Participation)` snapshot:

1. **Zero-Copy Prepared Evaluation**: Constructs `PreparedEvalRequest::new_shared` sharing `Arc<[ExprInput]>` (never cloning the underlying `Panel`) and evaluates via L2 `EvalEngine::evaluate_batch`.
2. **Sole One-Session Causal Lag (`alfars_expr::eval::lag_factor_panel_once`, `crates/alfars-expr/src/eval.rs:4933–4972`)**:
   - Let $X_{\text{raw}}[t, i]$ and $M_{\text{raw}}[t, i]$ be the evaluated scalar value and `Option<MissingReason>` at date row $t \in \{0, \dots, T-1\}$ and instrument column $i \in \{0, \dots, N-1\}$:
     $$
     (X_{\text{lag}}[t, i],\; M_{\text{lag}}[t, i]) = \begin{cases}
     \big(\texttt{None},\; \texttt{Some(NotInUniverse)}\big) & \text{if } t = 0 \;\land\; M_{\text{raw}}[0, i] = \texttt{Some(NotInUniverse)} \\
     \big(\texttt{None},\; \texttt{Some(Missing)}\big) & \text{if } t = 0 \;\land\; M_{\text{raw}}[0, i] \neq \texttt{Some(NotInUniverse)} \\
     \big(X_{\text{raw}}[t - 1, i],\; M_{\text{raw}}[t - 1, i]\big) & \text{if } t \ge 1
     \end{cases}
     $$
   - Carrying day $t - 1$'s membership mask alongside day $t - 1$'s factor value guarantees zero look-ahead into day-$t$ end-of-day universe membership or intraday halts (CR-205 PIT invariant).
   - Flattened cell buffer `values: Arc<[Option<f64>]>` (length $C = T \cdot N$, row-major cell `row * N + i`) yields `Some(v)` iff `M_lag[cell].is_none()` and `X_lag[cell] == Some(v)`.
3. **Bounded FIFO `PanelCache` (`panel.rs:70–148`)**:
   - Keyed strictly by `canonical = request.expression().canonical()` (the immutable phase `Panel`, returns, missingness, and `DataVersion` are fixed per evaluator instance).
   - Exact per-plane accounting:
     $$B_{\text{plane}}(C) = C \cdot \operatorname{sizeof}(\texttt{Option<f64>}) + 2 \cdot \operatorname{sizeof}(\texttt{usize})$$
     $$B_{\min} = B_{\text{plane}}(C) + \operatorname{sizeof}(\texttt{CacheEntry}) + 1, \qquad E_{\max} = \min\!\left(32,\; \left\lfloor \frac{\texttt{max\_cache\_bytes}}{B_{\min}} \right\rfloor\right)$$
   - Before insertion, checks `bytes = B_plane + key.capacity()` against `max_bytes - entry_slots`; evicts oldest FIFO entries (`entries.remove(0)`) until `entries.len() < E_max && allocated_bytes + bytes <= max_bytes`. When `E_max == 0`, runs transiently without allocating cache entries. Cache hits never consume or refund logical evaluation budgets.
4. **Cross-Sectional Mean Spearman Rank IC (`score_cells`, `panel.rs:327–367`)**:
   - Resolves return column matching `"return"` or `"1d:return"`.
   - For each date row $t \in \{0, \dots, T-1\}$, gathers pairwise-finite observations $\{(f_{t,i}, r_{t,i}) : f_{t,i}, r_{t,i} \text{ finite}\}$ and delegates directly to clean core L2 `alfars_diag::rank_ic(&factor_row, &return_row)` (1-based `-0.0`-normalized `average_ranks` + scale-invariant `pearson_corr`; see [stats-ic-hac-and-quantile.md](../../l2/alfars-diag/stats-ic-hac-and-quantile.md#12-centered-pearson-correlation-pearson_corr-pearson_corr_opt--spearman-rank-ic-rank_ic)).
   - Accumulates `sum += ic_t` and `measured_dates += 1` over every date where `rank_ic` returns `Some(ic_t)`.
   - Returns `(sum / measured_dates as f64, measured_dates)` if `measured_dates > 0`, else `(f64::NAN, 0)`.
   - Maps to typed `MineScoreEvidence`:
     - `score.is_finite() && measured_dates > 0` $\implies$ `Measured { signed_mean_rank_ic: score, measured_dates }`
     - `measured_dates == 0` $\implies$ `Rejected { reason: NoEligibleDates }`
     - `!score.is_finite() && measured_dates > 0` $\implies$ `Rejected { reason: NonFiniteDatedRankIc }`
     - Missing GP metadata score $\implies$ `Rejected { reason: EvaluationError }`

### 2.3 Canonical Deduplication & Pairwise `|corr| >= 0.95` Behavioral Clustering

1. **Stage A — Exact Canonical String Deduplication**:
   - Scan `drafts` in ascending `ordinal` order $0, 1, \dots, M - 1$.
   - Record first seen index for each `draft.canonical` in `canonical_representatives: HashMap<String, usize>` and append to `unique`.
   - Any subsequent draft sharing `draft.canonical` is assigned:
     - `disposition = MineEquivalenceDisposition::CanonicalDuplicate`
     - `canonical_representative = drafts[rep].canonical`
     - `numeric_representative = None`, `similarity = None`.
2. **Stage B — Order-Invariant Pairwise Numeric Equivalence Clustering**:
   - Sort `unique` ascending by lexicographic UTF-8 `drafts[i].canonical`. Sorting canonically guarantees that numeric cluster leaders depend **only** on the set of discovered expressions, never on generation or prompt ordering.
   - Maintain an ordered list `numeric_representatives = []`.
   - For each `index` in sorted `unique`:
     - Iterate `rep` in `numeric_representatives` in order and evaluate:
       $$\rho = \texttt{alfars\_diag::pearson\_corr\_opt}\big(V_{\text{lag}}(\text{rep}),\; V_{\text{lag}}(\text{index})\big)$$
       over the flattened length-$(T \cdot N)$ lagged Train panels.
       - `pearson_corr_opt` (`crates/alfars-diag/src/stats.rs:141–225`) performs zero-allocation two-pass paired finite Pearson correlation: drops any cell where either side is `None` or non-finite, requires `cnt >= 2` and non-zero max magnitude, rescales by `max_abs` only outside `[1e-50, 1e50]`, rejects near-constant series where `sd <= 1e-12 * (max_abs / scale)`, and clamps finite output to `[-1.0, 1.0]`.
     - **Greedy First-Match Absorption**: At the **first** representative satisfying $|\rho| \ge 0.95$ (catching both co-linear copies $\rho \ge +0.95$ and sign-flipped negations $\rho \le -0.95$), assign:
       - `disposition = MineEquivalenceDisposition::NumericEquivalent`
       - `canonical_representative = drafts[index].canonical`
       - `numeric_representative = Some(drafts[rep].canonical)`
       - `similarity = Some(rho)` *(retains signed $\rho \in [-1.0, -0.95] \cup [0.95, 1.0]$)*
       and stop scanning `numeric_representatives`.
     - If no existing representative matches ($|\rho| < 0.95$ or `None` for all), append `index` to `numeric_representatives` (remaining `MineEquivalenceDisposition::Distinct`).

### 2.4 Top-$K$ Validation Scoring, Ranking, Confidence Tiering & Source Expression Resolution

1. **Deterministic Validation Shortlist**:
   - Filter `numeric_representatives` to candidates with `draft.train.signed_score() == Some(s)`.
   - Sort by primary key **descending $|s|$** (`right_abs.total_cmp(&left_abs)`), secondary tie-breaker **ascending `canonical`** (`drafts[left].canonical.cmp(&drafts[right].canonical)`).
   - Truncate to `validation_limit` ($P$ for GP; $\min(\min(50, \lfloor \text{budget}/2 \rfloor), \text{budget} - \text{train\_evals})$ for external).
   - Score **only** the $\le K$ shortlisted candidates on the `validation` evaluator (`validation_evaluations = selected.len() as u64`). All non-shortlisted candidates receive `MineScoreEvidence::Rejected { reason: NotSelectedForValidation }`, preventing validation snooping on duplicates or low-IC drafts.
   - Emit `MineCandidateScore` for every draft with `simplification = SimplifyDecl { rule: "none", domain_preserved: true, nan_preserved: true, boundary_preserved: true }`, `direction = None`, and `node_count = draft.tree.structural().unique_nodes() as u64`.
2. **Recommendation Ordering**:
   - Filter `scores` to `equivalence.disposition == Distinct` AND `validation.signed_score() == Some(v)`.
   - Sort `(canonical_expression, v)` by **descending $|v|$** (`right.1.abs().total_cmp(&left.1.abs())`), breaking ties **ascending by `canonical_expression`**.
3. **Confidence Tiering (`crates/alfars-py/src/mine.rs:391–398, 416–418`)**:
   For $R = |\texttt{recommendations}|$:
   $$
   \operatorname{confidence}(R) = \begin{cases}
   \texttt{"none"} & R = 0 \\
   \texttt{"medium"} & 1 \le R \le 4 \\
   \texttt{"high"} & R \ge 5
   \end{cases}, \qquad
   \operatorname{valid}(R) \iff R > 0
   $$
4. **Deterministic Recommendation Source-Expression Resolution (`records::resolve_recommended_expressions`)**:
   Absorbed in Stage 2 from three duplicated loops (`crates/alfars-lab/src/local_mine.rs:1373–1385`, `crates/alfars-lab/src/local_mine_named.rs:1003–1015`, `crates/alfars-distributed/src/research.rs:3893–3908`):
   - For each `(canonical_expr, score)` in `recommendations` (preserving order):
     1. Select all candidates $c \in \texttt{candidates}$ satisfying:
        $$c.\texttt{canonical\_expression} = \texttt{canonical\_expr} \;\land\; c.\texttt{validation.signed\_score()} = \operatorname{Some}(v) \;\land\; \operatorname{bits}(v) = \operatorname{bits}(\texttt{score})$$
        *(Exact IEEE-754 `f64::to_bits()` comparison handles signed zero cleanly and precludes `NaN` ambiguity.)*
     2. Choose the **lexicographically minimum** original source string `min(c.expression.as_str())`.
     3. Fail closed with an integrity error if the matching set is empty (zero orphaned recommendations permitted).

---

## 3. Canonical Request/Record Fingerprinting & Bounded Allocation Preflight (`records` + `hash` + `distributed`)

### 3.1 Unified Domain-Separated SHA-256 Framing (`hash.rs` over L0a `Sha256Sink`)

All `alfars-mine` digests share a single pure-leaf module `hash.rs` wrapping L0a `Sha256Sink`, `Sha256Hex::from_bytes`, and `is_valid_sha256_hex` (replacing 7 duplicated `sha2` wrappers and dropping direct `sha2` from `Cargo.toml`):

$$
\operatorname{Digest}_{\text{framed}}(D, B) = \operatorname{Sha256Hex}\!\Big(\operatorname{SHA256}\big(D \;\|\; \operatorname{be64}(|B|) \;\|\; B\big)\Big)
$$

where $D$ is a NUL-terminated ASCII domain tag and $B$ is either compact `serde_json` bytes (struct field declaration order, `#[serde(deny_unknown_fields)]`, zero whitespace) or raw payload bytes. Civil ISO dates in prompt payloads (`"YYYY-MM-DD"`, fallback `"day-{days}"`) delegate to L0a `Date::to_civil()`, eliminating `chrono` while keeping prompt bytes bit-identical.

#### Authoritative Domain Separation Tag Registry

| Artifact / Field | Exact Domain Tag (Raw Bytes) | Exact Framed Payload Layout | Source Anchor |
|---|---|---|---|
| `MineRunRequest::deterministic_fingerprint` | `b"alfars.mine-run-request\0"` (`24` B) | `be64(\|J\|) \|\| J`, compact JSON of `MineRunRequest` (`DateRange` = `{"start":u32,"end":u32}`; `source` = `"Gp"` or `{"ExternalModel":{...}}`) | `run.rs:148` |
| `derive_gp_seed` (top 64 bits BE) | `b"alfars.mine-gp-seed\0"` (`20` B) | `be64(\|J\|) \|\| J`, compact JSON 5-tuple `[req_fp, train_fp, val_fp, cutoff_micros, generation]` | `scheduler.rs:2325, 2612, 2991` |
| `MineRunRecord.execution_fingerprint` | `b"alfars.mine-execution\0"` (`22` B) | `be64(\|J\|) \|\| J`, compact JSON 6-tuple `[req_fp, train_fp, val_fp, cutoff_micros, generation, source_plan]` | `distributed.rs:249`, `scheduler.rs:2640, 3090` |
| `MineRunRecord.input_fingerprint` | `b"alfars.mine-public-input\0"` (`25` B) | `be64(\|J\|) \|\| J`, compact JSON 4-tuple `[train_fp, val_fp, req_fp, source_plan]` *(note `train, val, req` order)* | `distributed.rs:276`, `scheduler.rs:2833, 3101` |
| `MineRunRecord.cutoff_fingerprint` | `b"alfars.mine-cutoff\0"` (`19` B) | `be64(\|J\|) \|\| J`, compact JSON 2-tuple `[cutoff_micros, generation]` | `distributed.rs:286`, `scheduler.rs:2843, 3111` |
| `MineRunRecord.test_declaration_fingerprint` | `b"alfars.mine-test-window\0"` (`24` B) | `be64(\|J\|) \|\| J`, compact JSON of `request.test` (`null` or `{"start":u32,"end":u32}`) | `distributed.rs:291`, `scheduler.rs:2847, 3115` |
| `MineRunRecord.deterministic_fingerprint` | `b"alfars.mine-run-record\0"` (`23` B) | `be64(\|J\|) \|\| J`, compact JSON of `MineRunRecord` with `deterministic_fingerprint = ""` | `run.rs:792` |
| `MineExternalSourceBatch.deterministic_fingerprint` | `b"alfars.mine-external-source-batch\0"` (`34` B) | `be64(\|J\|) \|\| J`, compact JSON with `deterministic_fingerprint = ""` | `run.rs:932` |
| `MineExternalRequestCheckpoint.deterministic_fingerprint` | `b"alfars.mine.external-request-checkpoint\0"` (`40` B) | `be64(\|J\|) \|\| J`, compact JSON with `deterministic_fingerprint = ""` | `run.rs:1032` |
| `local_external_request_id` (v1) | `b"alfars.mine.external-request\0"` (`29` B) | 7 length-prefixed UTF-8 strings `(graph_id, task_id, exec_inst_id, req_fp, provider, endpoint, model)` (`be64(len) \|\| utf8`) + trailing `be64(0)` | `run.rs:1109–1123` |
| v1 `prompt_hash` / `request_body_fingerprint` | `b"alfars.mine.external-prompt\0"` / `b"alfars.mine.external-request-body\0"` | Pair-framed `be64(\|sys\|) \|\| sys \|\| be64(\|user\|) \|\| user`; single-framed `be64(\|body\|) \|\| body` | `llm.rs:186, 191` |
| v2 Profile / Owner / Prompt / Body / Response / Source / Checkpoint | `b"alfars.mine.provider-{profile,owner,prompt,body,response,source,checkpoint}.v2\0"` | Single-framed compact JSON (`owner`: `[owner, plan]`; `prompt`: `[SYSTEM_PROMPT, user]`; `body`: raw HTTP bytes; `source` & `checkpoint`: unsigned `deterministic_fingerprint = ""`) | `provider.rs:248, 297, 440, 443, 627, 739, 824` |

### 3.2 Record Validation, Checked Evaluation Totals & Distributed Contract

1. **`MineRunRequest::validate` (`run.rs:102–130`)**:
   - Enforces `objective == "rank_ic"`, non-empty `universe`/`operators`/`fields`, closed budget range `6 <= budget <= 4096`, `max_task_allocation_bytes > 0`, strictly increasing non-zero `universe` (`u[i] < u[i+1]`, `0 not in universe`), unique non-blank `operators` and `fields`, strict disjoint causal windows `train.end() < validation.start()` and `test.is_some_and(|t| validation.end() >= t.start()) == false`, and for `ExternalModel`: valid HTTPS `/chat/completions` declaration with `1 <= max_candidates <= min(16, budget / 2)`.
   - Stage-2 `MineRunRequest::validate_operators` resolves every entry in `self.operators` against `OperatorRegistry::platform()` (replacing 4 upstream calls to `preflight_mine_operator_request` in `crates/alfars-lab/src/scheduler.rs:1933–1946`).
2. **Checked `u64` Evaluation Accounting (Closing `run.rs:844`)**:
   - Baseline `MineRunRecord::validate` checked `self.budget_used != self.train_evaluations + self.validation_evaluations` with unchecked `u64` addition.
   - Under ADR-019, `MineRunRecord::validate` and `seal_mine_run_record` compute:
     ```rust
     self.train_evaluations
         .checked_add(self.validation_evaluations)
         .is_none_or(|total| total != self.budget_used || total > self.request.budget)
     ```
     failing closed on arithmetic overflow as well as budget overrun.
3. **Canonical Roundtrip Verification (`decode_canonical`)**:
   - Every canonical carrier (`MineRunRequest`, `MineRunRecord`, `MineExternalSourceBatch`, `MineExternalRequestCheckpoint`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `ProviderSourceBatchV2`, `ProviderRequestCheckpointV2`) deserializes with `#[serde(deny_unknown_fields)]`, runs `.validate()`, re-encodes via `.encode_canonical()`, and asserts exact byte equality against the input slice — rejecting whitespace, reordered fields, non-canonical numbers, or unknown keys.
4. **Distributed Mining Contract (`distributed.rs`)**:
   - `DistributedMineDiscoveryPayload::validate` requires `format_version == 1`, `request.validate()`, **`request.test.is_none()`** (holdout windows are structurally barred from worker payloads), valid 64-hex `task_fingerprint`, `max_task_allocation_bytes > 0`, and `request.max_task_allocation_bytes <= u64::try_from(max_task_allocation_bytes).unwrap_or(u64::MAX)`.
   - Clean core `PortableMiningPhase { panel, returns, input_fingerprint, cutoff_micros, generation, calendar_fingerprint }` decouples `MineEngine::{execute_distributed_task, resume_distributed_task}` from `alfars_data::legacy::research::MiningTaskDataView`.
   - `validate_distributed_mine_result` enforces exact `gp_execution_decl` match, zero perturbations, `provenance.entries[i] == candidates[i].provenance`, and exact per-candidate GP provenance `request_id == format!("gp-{}-{}-{}", payload.task_fingerprint, generation, local_ordinal)` using checked `generation.checked_mul(population_size)` and `ordinal.checked_sub(generation_base)`.

### 3.3 Cap-Invariant Bounded Allocation Preflight (`mine_task_allocation_plan`, `run.rs:159–361`)

Every arithmetic step uses overflow-checked `checked_add`, `checked_mul`, `checked_sub`, and `usize::try_from` (never saturating or wrapping on overflow).

1. **Constants & Target-ABI Type Sizes**:
   - `OWNER_BASE = 65_536` (`64 KiB`), `SECRET_BOUND = 16_384` (`16 KiB`), `JSON_CELL_BOUND = 96`.
   - $W_{\text{cell}} = \operatorname{sizeof}(\texttt{f64}) + \operatorname{sizeof}(\texttt{Option<MissingReason>})$ (`9` B on 64-bit targets via Rust enum niche optimization), $S_{\text{score}} = \operatorname{sizeof}(\texttt{MineCandidateScore})$, $S_{\text{str}} = \operatorname{sizeof}(\texttt{String})$ (`24` B on 64-bit targets).
2. **Axis, Cell & Cap-Invariant Request Accounting**:
   - Inclusive phase day spans: $D_{\text{train}} = \text{train.end} - \text{train.start} + 1$, $D_{\text{val}} = \text{val.end} - \text{val.start} + 1$, $D = \max(D_{\text{train}}, D_{\text{val}})$.
   - With $N = |\text{universe}|$ and $F = |\text{fields}|$:
     $$C_{\text{cand}} = D \cdot N \cdot F, \qquad C_{\text{lbl}} = 2 D N, \qquad C_{\text{all}} = C_{\text{cand}} + C_{\text{lbl}}, \qquad A = 8 D + 8 N$$
     $$B_{\text{decl}} = \sum_{s \in \text{fields} \cup \text{operators}} |s|_{\text{UTF-8}}$$
   - **Exact-Cap Fixed-Point Adjustment (`run.rs:246–251`)**: Because `max_task_allocation_bytes` is serialized inside `MineRunRequest`, replace its actual decimal string length with the closed `u64::MAX` decimal width (`20` digits):
     $$B_{\text{req}} = |\operatorname{encode\_canonical}(\text{request})| - |\operatorname{decimal}(\texttt{max\_task\_allocation\_bytes})| + 20$$
     This guarantees `planned_peak_bytes` is mathematically independent of `max_task_allocation_bytes`, ensuring exact-cap idempotency (`cap = planned_peak_bytes` passes; `cap = planned_peak_bytes - 1` fails).
3. **Depth-6 Worst-Case Rendered Expression Length (`maximum_expression_bytes`, `run.rs:180–206`)**:
   $$L_1 = \max_{f \in \text{fields}} \big(3 + |f|_{\text{UTF-8}}\big)$$
   For $d = 2, 3, 4, 5, 6$:
   $$L_d = \max\!\left(L_{d-1},\; \max_{\text{op} \in \text{operators}} \left(|\text{op}| + 2 + 2 \cdot \max(0, k_{\text{op}} - 1) + \sum_{j=0}^{k_{\text{op}}-1} \begin{cases} 4 & \text{if slot } j \text{ is a parameter} \\ L_{d-1} & \text{otherwise} \end{cases}\right)\right)$$
   where $k_{\text{op}} = |\text{contract}(\text{op}).\text{input\_schema}|$.
4. **Five Live-Stage Peak Equations**:
   With $P_{\text{pop}} = \min(50, \lfloor \text{budget}/2 \rfloor)$, $S_{\text{cand}} = S_{\text{score}} + 8 L_6 + 4096$, $B_{\text{body}} = \texttt{external\_body\_bytes.unwrap\_or}(0)$, and $(B_{\text{cfg}}, K_{\text{ext}}, R_{\max})$ from `MineExternalModelDecl` (all `0` for `Gp`):
   $$
   \begin{aligned}
   P_{\text{typed}} &= 2 \cdot C_{\text{all}} \cdot W_{\text{cell}} + 6 A + 17 D N + 24 C_{\text{lbl}} + 8 B_{\text{decl}} + 65{,}536 \\
   P_{\text{owner}} &= 96 C_{\text{all}} + 32 A + 8 B_{\text{decl}} + B_{\text{req}} + 65{,}536 \\
   P_{\text{capture}} &= P_{\text{typed}} + 2 P_{\text{owner}} \\
   P_{\text{checkpoint}} &= 2 P_{\text{typed}} + 4 P_{\text{owner}} + 4 B_{\text{req}} + 65{,}536 \\
   P_{\text{gp\_search}} &= 2 P_{\text{typed}} + S_{\text{cand}} \cdot (\text{budget} + P_{\text{pop}}) + 2 P_{\text{owner}} + 65{,}536 \\
   P_{\text{ext\_src}} &= 2 B_{\text{body}} + 4 R_{\max} + S_{\text{cand}} \cdot K_{\text{ext}} + 8 B_{\text{cfg}} + \mathbf{1}_{K_{\text{ext}} > 0} \cdot 16{,}384 + 65{,}536 \\
   P_{\text{ext\_ckpt}} &= 2 P_{\text{ext\_src}} + 2 B_{\text{req}} + 65{,}536 \\
   P_{\text{publish}} &= 2 P_{\text{owner}} + 2 \cdot S_{\text{cand}} \cdot \text{budget} + P_{\text{ext\_src}} + 4(S_{\text{str}} + 256) + 65{,}536
   \end{aligned}
   $$
   $$\texttt{planned\_peak\_bytes} = \max\big(P_{\text{capture}},\; P_{\text{checkpoint}},\; P_{\text{gp\_search}},\; P_{\text{ext\_ckpt}},\; P_{\text{publish}}\big)$$
   Fail closed if $\texttt{planned\_peak\_bytes} > \texttt{request.max\_task\_allocation\_bytes}$.
5. **Provider V2 Additive Preflight (`prepare_provider_request`, `provider.rs:412–430`)**:
   $$P_{\text{prov}} = 48 \cdot R_{\max} + 8 \cdot |B_{\text{body}}| + (262{,}144 + 1{,}048{,}576) + \texttt{baseline}$$
   where $\texttt{baseline} = \texttt{mine\_task\_allocation\_plan}(\text{request}, \text{Some}(|B_{\text{body}}|)).\texttt{planned\_peak\_bytes}$, rejected if $P_{\text{prov}} > \texttt{request.max\_task\_allocation\_bytes}$ or on checked overflow; checkpoint byte cap is $16 \cdot R_{\max} + 65{,}536$ (upper-bounded by `MAX_CHECKPOINT_BYTES = 16 * 1_048_576 + 65_536 = 16_842_752` B).

---

## 4. Zeroized Credential Resolution & 3-State CAS Provider Checkpointing (`external` + `llm` + `provider`)

### 4.1 L1 `SecretBytes` Zeroization Boundary & `.env` Security Protocol

ADR-019 closes both baseline credential vulnerabilities (`llm::Secret` un-zeroized `Vec<u8>` + un-zeroized `"Bearer "` header at `llm.rs:251–272`, and raw `.env` `std::fs::File::open` at `provider.rs:513`) by converging both v1 (`llm`) and v2 (`provider`) onto L1 `alfars_persistence::fs::credential::{SecretBytes, CredentialReadPolicy, read_secret_bytes}` via shared `external.rs` (eliminating direct `zeroize` from `alfars-mine`):

1. **Zeroized Secret Lifecycle (`SecretBytes::from_bytes`)**:
   - L1 `SecretBytes` wraps `Zeroizing<Vec<u8>>` with redacted `Debug` (`"SecretBytes([REDACTED])"`).
   - **Authorization Header Construction**: Allocates a `SecretBytes` buffer via `try_reserve_exact(7 + secret.as_slice().len())`, writes `b"Bearer "` followed by `secret.as_slice()`, constructs `HeaderValue::from_bytes(...)`, marks **`header.set_sensitive(true)`**, and drops the `SecretBytes` wrapper immediately so the `"Bearer "` temporary buffer is wiped before returning.
   - **Environment Variable Resolution (Provider V2)**: Calls `std::env::var(&profile.api_key_env)` and immediately wraps `value.into_bytes()` in `SecretBytes::from_bytes(...)` before trimming and validating printable ASCII bytes (`0x21..=0x7E`, `1..=16_384` bytes). No credential byte ever enters a `Display`, `Debug`, error string, prompt body, or checkpoint record.
2. **L1 `read_secret_bytes` Physical Filesystem Guarantees (`crates/alfars-persistence/src/fs/credential.rs:55–207`)**:
   - **Policies**:
     - v1 `api_key_file`: `max_bytes = 16_384`, `allowed_unix_modes = &[0o400, 0o600]`, `require_same_owner = true`, `reject_nul_bytes = true` (after `expand_home`, rejecting `..` parent-dir components and relative paths).
     - v2 `.env` fallback: `max_bytes = 1_048_576` (`MAX_ENV_BYTES`), `allowed_unix_modes = &[0o400, 0o600]`, `require_same_owner = true`, `reject_nul_bytes = true`.
   - **Unix 5-Layer Anti-TOCTOU Protocol**:
     1. Pre-open `lstat` (`symlink_metadata`): reject symlinks; verify `is_file()`, `nlink == 1` (rejects hardlink aliases), `uid == geteuid()`, and `(mode & 0o177) == 0 && allowed_unix_modes.contains(&(mode & 0o777))`.
     2. Non-following open: `rustix::fs::open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0)` (kernel rejects terminal symlink race with `ELOOP`).
     3. Post-open `fstat` on the opened descriptor: re-verify all 4 metadata invariants.
     4. Identity continuity check: assert `(opened_meta.dev(), opened_meta.ino()) == (path_meta.dev(), path_meta.ino())`, closing the check-to-open race window.
     5. Bounded zeroized streaming read: `Zeroizing<[u8; 4096]>` chunk buffer with `checked_add` and `try_reserve`, failing closed with `LimitExceeded` if payload exceeds `max_bytes` or contains a forbidden NUL byte.
   - **Windows Verification**: Fixed local NTFS volume, non-reparse ancestor chain held without `FILE_SHARE_DELETE`, owner SID match, and protected owner-only DACL (`FileReadSynchronize`).
3. **Provider V2 Precedence & Strict Literal `.env` Parser (`provider.rs:497–572`)**:
   - **Strict Env-First Precedence**: If `profile.api_key_env` is present in the process environment, its value is authoritative — an empty, oversized, or non-Unicode environment value **fails closed** immediately without falling back to `env_file`.
   - **Literal `.env` Fallback**: Invoked strictly on `VarError::NotPresent`. Parses line-by-line (skipping blanks and `#` comments, stripping optional `export `), rejects malformed assignments for the target key, rejects duplicate assignments for the target key, supports unquoted (` #` inline comment) or single/double-quoted literals (rejecting unclosed quotes or non-comment trailing text), and validates printable ASCII `0x21..=0x7E` with length $\in [1, 16\_384]$.

### 4.2 Hardened Non-Redirect / Non-Retry HTTPS Client & Bounded Body Read (`external.rs`)

- **Strict URL Admission**: Requires `https` scheme, non-empty host, empty username, `None` password, `None` query, `None` fragment, length $\le 4096$, and path ending in `"/chat/completions"`.
- **Single-Shot Non-Redirect Client**: Configured with `.timeout(Duration::from_micros(timeout_micros))`, **`.redirect(reqwest::redirect::Policy::none())`** (prevents `Authorization: Bearer` header exfiltration via 30x redirects), and **`.retry(reqwest::retry::never())`** (prevents silent double-billing on paid completions after transport timeout).
- **Bounded `cap + 1` Body Reading**:
  - **v1 (`read_bounded`)**: Rejects `Content-Length > cap` up front; reserves `cap.checked_add(1)` via `try_reserve_exact`; reads via `reader.take(cap + 1)`; rejects if `bytes.len() > cap`.
  - **v2 (`ReqwestProviderWire`)**: Reads in `8192`-byte chunks up to `cap + 1`; if `bytes.len() > cap`, a mid-stream read error occurs, or `Content-Length != bytes.len()`, truncates `bytes` to `cap` and sets `body_complete = false`, returning `ProviderResponseV2 { status, body, body_complete }` so the `Received` checkpoint durably captures the exact bounded outcome.

### 4.3 3-State CAS Provider V2 Checkpoint State Machine (`provider.rs:801–1201`)

Provider V2 checkpoints are stored under deterministic key `format!("mine.provider.v2.{}", hash("alfars.mine.provider-owner.v2\0", &(owner, &plan)))` via `ProviderCheckpointStore::{load, insert_if_absent, compare_exchange}`:

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Absent : Credential invalid/missing (0 writes, 0 network calls)
    Absent --> Running : insert_if_absent(Running) == true [write-ahead paid-attempt lock]
    Absent --> ObserveRace : insert_if_absent(Running) == false [reload winner, 0 network calls]

    Running --> Running : wire.send_once Err / crash -> Err(Ambiguous(key)) [requires_reconciliation = true, NEVER resend]
    Running --> Received : wire.send_once Ok(resp) + CAS(Running -> Received) == true

    Received --> Received : decode_provider_source Err (non-2xx, truncated, bad model/JSON) -> Err(Invalid|Resource) [requires_reconciliation = false, NEVER resend]
    Received --> Completed : decode Ok + CAS(Received -> Completed) == true [or concurrent identical Completed bytes]

    Completed --> Completed : Idempotent replay (0 credentials, 0 network calls; re-decodes response & asserts source_batch == recomputed)
    ObserveRace --> Running : Observed Running -> Err(Ambiguous)
    ObserveRace --> Received : Observed Received -> decode & CAS -> Completed
    ObserveRace --> Completed : Observed Completed -> verify & return
```

#### Formal State Invariants & Transition Matrix

| Current State | Structural Invariants (`ProviderRequestCheckpointV2::validate`) | Action on `complete_provider_request` | Network Sends | Credential Required? |
|---|---|---|---|---|
| **`Absent`** | Key not present in store | Validate `prepared == prepare_provider_request(...)`, load credential *first*, seal `Running`, `insert_if_absent` $\to$ if won, `send_once` $\to$ CAS `Received` $\to$ observe | $\le 1$ (0 if credential fails or insert race lost) | Yes |
| **`Running`** | `response == None`, `owner` & `plan` match, canonical SHA-256 valid | Fail closed immediately with `Err(ProviderError::Ambiguous(key))` (`requires_reconciliation() == true`) | **0** | No |
| **`Received`** | `response == Some(r)` with `100 <= r.status <= 599` and `r.body.len() <= max_response_bytes` | Run `decode_provider_source(r, request, prepared)`: on decode failure return `Err(Invalid \| Resource)` (`requires_reconciliation() == false`, leaving `Received` untouched); on success seal `Completed` and CAS `Received -> Completed` (accepting a concurrent CAS loss iff stored bytes equal `completed_bytes` bit-for-bit); reject if `accepted_count == 0` | **0** | No |
| **`Completed`** | `response == Some(r)` with `r.body_complete`, `200 <= r.status <= 299`, `r.fingerprint() == source_batch.response_fingerprint`, full `source_batch`–`plan` join valid | Re-run `decode_provider_source(r, request, prepared)` and assert `**source_batch == recomputed` (tamper/grammar-drift guard); reject if `accepted_count == 0`; return `Ok(source_batch)` | **0** | No |

- **Stage-2 Absorbed Read-Only Inspection & Verification (`provider.rs`)**:
  - `inspect_provider_checkpoint` (replacing `local_mine.rs:1008–1051`): Loads `key`, canonically decodes, validates `(owner, plan)` binding, and reports `Absent | Running (ReconciliationRequired) | Received | Completed` without network or write side effects.
  - `verify_completed_provider_source` (replacing `local_mine.rs:1215–1254` and `local_mine_named.rs:234–266`): Loads `key`, canonically decodes, validates `(owner, plan)` binding, and asserts `ProviderRequestStateV2::Completed { source_batch }` matches the caller's persisted `ProviderSourceBatchV2` identically.
- **v1 (`llm`) 2-State Contrast**: External LLM v1 persists `MineExternalRequestState::{Running, Completed { source_batch }}` in L1 `CheckpointStore` under `lab.mine.external.{execution_instance_id}` using `insert_if_absent_exact` and `compare_exchange_exact`; because v1 omits the intermediate `Received` raw-receipt state, a post-HTTP-200 decode error leaves the checkpoint in `Running` (`Ambiguous`), whereas v2's `Received` state distinguishes known provider payload failures (`requires_reconciliation() == false`) from ambiguous transport outages (`requires_reconciliation() == true`).

---

## 5. Independent Stdlib-Only Pure-Python Reference Oracle (`py-alfars/tests/oracles/mining_gp_oracle.py`)

Under ADR-019 Stage 3, `py-alfars/tests/oracles/mining_gp_oracle.py` and CI-gated `py-alfars/tests/test_mine_core.py` provide independent offline cross-verification for `alfars-mine` and the 3-place synchronized Python core entrypoints (`alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, `alfars.run_gp_mine`; see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 5.1 Hard Independence & Stdlib-Only Discipline

- **Permitted imports strictly (Python standard library ONLY)**: `dataclasses`, `hashlib`, `json`, `math`, `struct`, `typing`.
- **Strictly forbidden**: `alfars`, `numpy`, `scipy`, `pandas`, `polars`, `pyarrow`, and every other third-party or optional package — hermetically enforced in CI under the `sys.meta_path` optional-dependency import blocker.
- **Zero shared implementation**: Every PRNG shift step, length-prefixed SHA-256 framer, allocation stage formula, expression grammar parser, two-pass Pearson correlation kernel, equivalence clusterer, recommendation resolver, and 3-state CAS checkpoint simulator is authored independently from Sections 1–4.

### 5.2 Five Independent Oracle Families

```mermaid
flowchart LR
    O1["(1) oracle_xorshift64_star & oracle_derive_gp_seed (64-bit masked recurrence, 0-seed guard, SHA-256 framed seed)"] --> GATE["test_mine_core.py & test_human_oracles.py (Offline CI Gate)"]
    O2["(2) oracle_mine_request_fingerprint & oracle_plan_mine_allocation (Compact JSON SHA-256 & 5-stage overflow-checked peak bytes)"] --> GATE
    O3["(3) oracle_validate_mine_grammar (Independent recursive-descent parser, op/field closure & depth <= max_depth)"] --> GATE
    O4["(4) oracle_numeric_equivalence_cluster & oracle_rank_shortlist (Pure-Python pearson_corr_opt, |corr| >= 0.95 clustering, sort & confidence)"] --> GATE
    O5["(5) oracle_resolve_recommended_expressions & oracle_provider_checkpoint_state_machine (IEEE-754 bits + min() expr; 3-state CAS protocol)"] --> GATE
```

#### (1) `oracle_xorshift64_star(state, count)` & `oracle_derive_gp_seed(request_fp, train_fp, val_fp, cutoff_micros, generation)`
- Implements §1.1 using explicit 64-bit unsigned masking (`MASK64 = (1 << 64) - 1`):
  - Applies non-zero guard (`state = 0x9E37_79B9_7F4A_7C15 if state == 0 else state`), then `x ^= (x >> 12)`, `x ^= ((x << 25) & MASK64)`, `x ^= (x >> 27)`, `out = (x * 0x2545_F491_4F6C_DD1D) & MASK64`.
- Implements §1.2 via `json.dumps([request_fp, train_fp, val_fp, cutoff_micros, generation], separators=(",", ":"), ensure_ascii=False).encode("utf-8")` and `hashlib.sha256(b"alfars.mine-gp-seed\x00" + struct.pack(">Q", len(b)) + b).digest()`, extracting `struct.unpack(">Q", digest[:8])[0]`.
- Verifies **0 bitwise difference** on PRNG sequences (including `seed == 0`, `seed == 1`, `seed == 42`, `seed == u64::MAX`) and derived GP seeds.

#### (2) `oracle_mine_request_fingerprint(request_dict)` & `oracle_plan_mine_allocation(request_dict, operator_schemas, external_body_bytes=None, *, wire_cell_bytes=9, candidate_score_bytes=..., string_bytes=24)`
- Serializes `MineRunRequest` in exact Rust struct declaration order (`objective`, `universe`, `operators`, `fields`, `train`, `validation`, `test`, `budget`, `max_task_allocation_bytes`, `source`) using compact JSON (`separators=(",", ":")`) and computes `hashlib.sha256(b"alfars.mine-run-request\x00" + struct.pack(">Q", len(raw)) + raw).hexdigest()`, enforcing every `MineRunRequest::validate` rule.
- Independently evaluates all 5 stages ($P_{\text{capture}}, P_{\text{checkpoint}}, P_{\text{gp\_search}}, P_{\text{ext\_ckpt}}, P_{\text{publish}}$) and `maximum_expression_bytes` (depths $1 \dots 6$) with explicit `u64` overflow checks (`0 <= v < 2**64`) and the cap-invariant `request_bytes = len(raw) - len(str(cap)) + 20` fixed-point formula.
- Takes target-ABI layout sizes `(wire_cell_bytes, candidate_score_bytes, string_bytes)` explicitly so `repr(Rust)` struct layout remains portable across toolchains while verifying **exact byte-count parity** (`0` byte difference) on every stage and exact-cap pass/fail boundary (`cap == planned_peak_bytes` vs. `cap == planned_peak_bytes - 1`).

#### (3) `oracle_validate_mine_grammar(expression, allowed_operators, allowed_fields, max_depth=6)`
- Independent pure-Python lexer + recursive-descent expression parser handling numeric literals, unary `-`/`+`, binary `+`/`-`/`*`/`/` (mapped to their canonical operator closure `add`/`sub`/`mul`/`div`/`neg`), frequency-prefixed or bare column identifiers (`1d:close`, `close`), and function calls `op(arg1, ...)`.
- Checks: (a) parse & operator arity/parameter validity (`ParseError`), (b) operator closure $\subseteq$ `allowed_operators` (`OperatorNotAllowed`), (c) base field names $\subseteq$ `allowed_fields` (`FieldNotAllowed`), and (d) tree depth $\le$ `max_depth` (`ComplexityLimitExceeded`).
- Returns exact `(accepted: bool, rejection_reason: Optional[str])` cross-checked against `alfars.validate_mine_grammar`, `grammar::validate_checked_grammar`, and `grammar::classify_candidate`.

#### (4) `oracle_numeric_equivalence_cluster(drafts, threshold=0.95)` & `oracle_rank_shortlist(clustered_drafts, validation_scores, validation_limit)`
- Independent two-pass pure-Python `oracle_pearson_corr_opt(xs, ys)` over `Sequence[Optional[float]]`:
  - Pass 1 counts jointly finite non-`None` pairs and finds `max_abs_x`, `max_abs_y`; rejects if `cnt < 2` or `max_abs == 0.0`; picks `scale = 1.0 if 1e-50 <= max_abs <= 1e50 else max_abs`.
  - Pass 2 computes centered `mx, my`, `cov`, `sxx`, `syy`; enforces scale-relative dispersion guard `sd <= 1e-12 * (max_abs / scale)`; computes `denom = math.sqrt(sxx * syy)` when finite and `> 1e-250` else `math.sqrt(sxx) * math.sqrt(syy)`; clamps `corr` to `[-1.0, 1.0]`.
- Executes Stage A canonical dedup (ordinal order), lexicographic canonical sort of unique candidates, and Stage B greedy first-match clustering at `abs(corr) >= 0.95` (recording signed `similarity` and exact `Distinct` / `CanonicalDuplicate` / `NumericEquivalent` disposition).
- Executes top-$K$ shortlist selection (descending `abs(train_ic)`, tie-break ascending `canonical`, truncate to `validation_limit`), validation filtering, recommendation ranking (descending `abs(val_ic)`, tie-break ascending `canonical`), and confidence tiering (`0 -> "none"`, `1..=4 -> "medium"`, `>= 5 -> "high"`).

#### (5) `oracle_resolve_recommended_expressions(candidates, recommendations)` & `oracle_provider_checkpoint_state_machine(actions)`
- **Recommendation source resolution**: Matches `(canonical, score)` against `candidates` using exact IEEE-754 double bit patterns (`struct.pack(">d", v) == struct.pack(">d", score)`), picks lexicographic `min(c.expression)`, and raises `ValueError` fail-closed when no owning candidate exists.
- **3-State CAS Checkpoint State Machine**: Independently simulates an atomic CAS store (`Absent`, `Running`, `Received`, `Completed`) over `ProviderRequestCheckpointV2` digests (`b"alfars.mine.provider-checkpoint.v2\0"`, `b"alfars.mine.provider-owner.v2\0"`, `b"alfars.mine.provider-response.v2\0"`, `b"alfars.mine.provider-source.v2\0"`), asserting:
  - Missing/invalid credential leaves state `Absent` with `0` wire calls;
  - `insert_if_absent` race loss never invokes the wire;
  - Transport failure leaves `Running` and returns `Ambiguous` (`requires_reconciliation = True`) on both first call and every retry (`0` extra sends);
  - Truncated / non-2xx / mismatched-model / malformed-JSON response transitions `Running -> Received`, returns non-ambiguous failure (`requires_reconciliation = False`), and never resends on retry;
  - Valid receipt transitions `Received -> Completed` (tolerating an identical concurrent CAS completion);
  - Replay on `Completed` requires zero credentials, triggers `0` wire calls, and detects any tampered `source_batch` against retained `response`.

### 5.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Family | Target Rust / Python Entrypoints | Required Verification Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_xorshift64_star` & `oracle_derive_gp_seed`** | `gp::xorshift64`, `records::derive_gp_seed`, `alfars.run_gp_mine` | Multi-step PRNG draws for `seed in {0, 1, 7, 42, u64::MAX}`; 5-tuple SHA-256 seed derivation parity (`Sha256Sink` vs. `hashlib.sha256`); identical rerun determinism | **`0` bitwise diff** on every `u64` PRNG output and derived GP seed |
| **2** | **`oracle_mine_request_fingerprint` & `oracle_plan_mine_allocation`** | `MineRunRequest::{deterministic_fingerprint, validate}`, `mine_task_allocation_plan`, `alfars.plan_mine_allocation` | Operator-order sensitivity; valid/invalid `budget` (`5, 6, 4096, 4097`); overlapping windows; non-sorted/zero universe; exact-cap fixed point (`cap == peak` pass, `cap == peak - 1` fail); GP vs. ExternalModel stages; `u64` overflow rejection | **`0` bitwise diff** on 64-char hex fingerprint; **exact (`0`-byte diff)** `planned_peak_bytes` and error-class parity |
| **3** | **`oracle_validate_mine_grammar`** | `grammar::{validate_checked_grammar, classify_candidate}`, `alfars.validate_mine_grammar` | Valid nested expressions (`depth <= 6`); syntax/arity errors (`ParseError`); disallowed surface & desugared operators (`OperatorNotAllowed`); disallowed fields with/without `1d:` prefix (`FieldNotAllowed`); `depth == 6` pass vs. `depth == 7` fail (`ComplexityLimitExceeded`) | **Exact** boolean admissibility and `MineExternalCandidateRejection` variant parity |
| **4** | **`oracle_numeric_equivalence_cluster` & `oracle_rank_shortlist`** | `evaluator::correlation`, `search::{finalize_candidates, run_gp_search, run_external_search}`, `alfars.run_gp_mine`, `MineRecommendations.confidence` | Canonical duplicates; positive ($\rho \ge +0.95$) and negated ($\rho \le -0.95$) numeric twins vs. distinct ($\|\rho\| = 0.9499$); shuffled discovery order invariance; extreme scale (`1e-80`, `1e80`) & near-constant dispersion guard; exact `abs(ic)` ties broken by `canonical`; validation cap truncation; confidence tiers (`0`, `1`, `4`, `5`, `10`) | **`atol = 1e-12`** on `similarity` and `rank_ic`; **exact** `MineEquivalenceDisposition`, representative assignment, shortlist order, recommendation order, and confidence string parity |
| **5** | **`oracle_resolve_recommended_expressions` & `oracle_provider_checkpoint_state_machine`** | `records::resolve_recommended_expressions`, `provider::{complete_provider_request_with_wire, inspect_provider_checkpoint, verify_completed_provider_source}` | Multiple original forms sharing one canonical key (lexicographic `min()`); `-0.0` vs `+0.0` bit-exact matching; orphaned recommendation rejection; all 3-state CAS paths (`Absent -> Running -> Received -> Completed`, lost insert race, transport timeout `Ambiguous`, truncated/bad-model `Received` non-retry, zero-credential `Completed` replay, tampered `source_batch`) | **`0` bitwise diff** on checkpoint digests & keys; **exact** resolved expression list, state transitions, wire send count (`0` or `1`), and error-class / `requires_reconciliation` parity |

---

## 6. Time, Space & I/O Complexity Summary

Let $P \le 64$ be the GP population size ($P \le 50$ via `gp_execution_decl`), $G$ the generation count, $M \le \texttt{budget} \le 4096$ the total candidate drafts, $U \le M$ the canonically unique drafts, $R \le U$ the numerically distinct representatives, $K \le \min(R, \texttt{validation\_limit})$ the shortlisted validation candidates, $V \le 10{,}000$ and $E \le 40{,}000$ the AST unique node and edge counts, $T$ and $N$ the phase trading dates and instruments ($C = T \cdot N$ cells), $O_{\text{ops}}$ and $F_{\text{fields}}$ the request operator and field counts, $K_{\text{cache}} \le 32$ the bounded `PanelCache` slot cap, $B_{\text{env}} \le 1\text{ MiB}$ the `.env` file size, and $B_{\text{resp}} \le 1\text{ MiB}$ the provider response size.

| Module & Operation | Time Complexity | Auxiliary Space | I/O, Syscall & Network Profile |
|---|---|---|---|
| `gp::xorshift64` | $O(1)$ | $O(1)$ | Pure CPU, 0 I/O |
| `hash::domain_sha256` / `records::derive_gp_seed` (`Sha256Sink`) | $O(\|B\|)$ | $O(1)$ hash state (+ $O(\|B\|)$ JSON encode) | Pure CPU, 0 I/O |
| `grammar::validate_checked_grammar` / `classify_candidate` | $O(\|\text{expr}\| + V + E + V_{\text{op}} O_{\text{ops}} + V_{\text{fld}} F_{\text{fields}})$ | $O(V + E)$ | Pure CPU, 0 I/O |
| `records::mine_task_allocation_plan` | $O(6 \cdot O_{\text{ops}} + F_{\text{fields}} + \|\text{req}\|)$ | $O(\|\text{req}\|)$ | Pure CPU, 0 I/O |
| `gp::build_tree` / `collect_paths` / `crossover` / `mutate` | $O(V + E)$ (explicit stack, atomic `Let`) | $O(V)$ | Pure CPU, 0 I/O |
| `gp::initial_population` | $O(P \cdot 65 \cdot (V + E))$ bounded attempts | $O(P \cdot V)$ | Pure CPU, 0 I/O |
| `evaluator::PanelFitnessEvaluator::score_prepared` (cache hit) | $O(K_{\text{cache}} + T \cdot N \log N)$ | $O(N)$ row scratch | Pure CPU, 0 I/O |
| `evaluator::PanelFitnessEvaluator::score_prepared` (cache miss) | $O(\text{eval}(V, T, N) + T \cdot N \log N)$ | $O(C)$ lagged plane (capped by `max_cache_bytes`) | Pure CPU, 0 I/O |
| `evaluator::correlation` (`alfars_diag::pearson_corr_opt`) | $O(C)$ (2-pass paired finite) | $O(1)$ (zero heap allocation) | Pure CPU, 0 I/O |
| `search::finalize_candidates` | $O(M + U \log U + U \cdot R \cdot C + R \log R + K \cdot (\text{eval} + T \cdot N \log N))$ | $O(M + \text{cache})$ | Pure CPU, 0 I/O |
| `records::resolve_recommended_expressions` | $O(\|\text{recs}\| \cdot M)$ | $O(\|\text{recs}\|)$ | Pure CPU, 0 I/O |
| `records::seal_mine_run_record` / `MineRunRecord::validate` | $O(\|R_{\text{json}}\| + \|\text{recs}\| \cdot M)$ | $O(\|R_{\text{json}}\|)$ | Pure CPU, 0 I/O |
| `distributed::validate_distributed_mine_result` | $O(\|R_{\text{json}}\| + M)$ | $O(\|R_{\text{json}}\|)$ | Pure CPU, 0 I/O |
| `external::load_secret` / L1 `read_secret_bytes` | $O(B_{\text{env}})$ | $O(B_{\text{env}})$ zeroized | Unix: `lstat` + `open(O_NOFOLLOW\|O_CLOEXEC)` + `fstat` + $\lceil B_{\text{env}}/4096 \rceil$ `read` |
| `provider::complete_provider_request` (cold run) | $O(B_{\text{resp}} + K_{\text{ext}} \cdot (V + E))$ | $O(B_{\text{resp}})$ | $\le 1$ HTTPS POST (`0` redirects, `0` retries) + 1 `insert_if_absent` + 2 `compare_exchange` |
| `provider::complete_provider_request` (`Completed` replay) | $O(B_{\text{resp}} + K_{\text{ext}} \cdot (V + E))$ | $O(B_{\text{resp}})$ | 1 checkpoint `load`; **0 credential reads, 0 network calls** |
| `provider::{inspect_provider_checkpoint, verify_completed_provider_source}` | $O(B_{\text{resp}})$ | $O(B_{\text{resp}})$ | 1 read-only checkpoint `load`; **0 writes, 0 network calls** |
