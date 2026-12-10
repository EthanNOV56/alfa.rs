# `alfars-expr` Frontend Compilation, DAG CSE, Warmup Inference & Partition Slicing Algorithms

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr`)** · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md)

This document specifies the explicit-stack parsing, structural canonicalization, DAG common subexpression elimination (CSE), registry-driven warmup inference, partition slicing, and explicit non-causal label-mode AST rewriting algorithms in `alfars-expr::{ast, operator, checked, parser, eval}`.

---

## 1. Bounded Explicit-Stack Lexer & Pratt Parser (`parser`, `ast`)

### 1.1 Hard Resource Budgets & Stack-Overflow Immunity
All expression inputs—whether parsed from DSL source, constructed programmatically, or deserialized—are bounded by five compile-time constants enforced **before** allocating unbounded AST nodes or risking OS call-stack overflow:

| Constant | Value | Enforcement Point | Failure Variant |
|---|---|---|---|
| `MAX_SOURCE_BYTES` | `1_048_576` (1 MiB) | `lex()` entry check before reserving `Vec<char>` | `FactorError::ResourceLimit` |
| `MAX_LEXICAL_TOKENS` | `80_000` | `push_token()` checked increment + `try_reserve(1)` | `FactorError::ResourceLimit` |
| `MAX_PROGRAM_NODES` | `10_000` | Incremental `Parser::allocate()` & exact `Expr::admit()` | `FactorError::ResourceLimit` |
| `MAX_PROGRAM_EDGES` | `40_000` | Projected `edges + pending_call_edges` check in `Parser` & exact `Expr::admit()` | `FactorError::ResourceLimit` |
| `MAX_PROGRAM_DEPTH` | `10_000` | Incremental conservative depth map in `Parser::allocate()` & exact `Expr::admit()` | `FactorError::ResourceLimit` |

Every traversal in `ast`, `checked`, `parser`, and `eval`—including `PartialEq`, `Debug`, `admit`, `canonical`, `render_source`, `check_expression`, `eval_expression`, and `Drop` for both `Expr` and `CanonRope`—is strictly **iterative** over heap-allocated worklists (`Vec<Frame>`).

- **Iterative `Drop` with `OnceLock` leaf sentinel**: Dropping a 10,000+ deep unary chain or a concurrently shared `Arc<Expr>` on a 64 KiB thread stack cannot recurse on `Arc<Expr>::drop`. `Expr::drop` swaps each child `Arc<Expr>` with a shared static `OnceLock<Arc<Expr>>` sentinel (`Expr::Literal(Literal::Null)`), pushes detached children onto a `Vec<Arc<Expr>>`, and unpacks each node via `Arc::into_inner` until the worklist empties. `CanonRope::drop` uses the identical sentinel-swap loop.

### 1.2 Single-Pass Lexer & Redundant-Parenthesis Collapse
1. **Context-sensitive newline suppression (`lex`)**:
   - Tracks nesting depth across `(` / `)` and `[` / `]`.
   - Suppresses `\n` (treating it as whitespace rather than a statement separator `Tok::Newline`) whenever:
     - `parenthesis_depth > 0`,
     - the preceding token is an infix operator (`Tok::Op`) or `Tok::Assign`, or
     - the next non-horizontal-whitespace character begins an infix line continuation (`+`, `*`, `/`, `^`, `&`, `|`, or `-` followed by `' '` or `'\t'`).
   - Strips `# ... \n` line comments in-place.
2. **Literal & frequency-prefixed field tokenization**:
   - Numeric scans accept integer, decimal, and scientific notation (`[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?`).
   - If immediately followed by ASCII letters:
     - Followed by `:` and an identifier → `Tok::Field("<freq>:<name>")` (e.g., `1d:close`, `1q:net_profit`).
     - Otherwise → `Tok::FreqWord("<freq>")` (valid strictly inside `align()` targets and `group_by()` keys).
   - Quoted string literals (`"..."` or `'...'` with `\n`, `\t`, `\r`, `\\`, `\"`, `\'` escapes) lower during prefix parsing to deterministic `i64` category hashes via L0a `alfars_core::stable_category_hash_i64` (ADR-010 Q2 lift from L1 storage internals).
3. **Linear redundant-parenthesis collapse (`collapse_redundant_parentheses`)**:
   - Builds a `matching: Vec<Option<usize>>` bracket-pair table in one $O(L)$ stack pass over the token stream ($L \le 80{,}000$).
   - Marks outer redundant grouping pairs `((...))` (`matching[i] == matching[i + 1] + 1`) for removal **unless** preceded by `Tok::Ident(_)` (preserving function-call delimiters).
   - Ensures deeply parenthesized scalars such as `(((...1...)))` of depth $> 10{,}000$ collapse in $O(L)$ time without exhausting parser task capacity.

### 1.3 Explicit-Stack Pratt Precedence Machine & SSA `Let` Sharing
`Parser::parse_expr` executes an explicit continuation stack `tasks: Vec<Task>` paired with an operand stack `values: Vec<Arc<Expr>>`:

| Precedence | Associativity | Operators / Syntax | Canonical AST Form |
|---|---|---|---|
| `1` | Left | `\|`, `or` | `Expr::Binary { op: "or" }` |
| `2` | Left | `&`, `and` | `Expr::Binary { op: "and" }` |
| `3` | Left | `>`, `>=`, `<`, `<=`, `==`, `!=`, `gt`, `ge`, `lt`, `le`, `eq`, `ne` | `Expr::Binary { op }` |
| `4` | Left | `+`, `-` | `Expr::Binary { op: "add" \| "sub" }` |
| `5` | Left | `*`, `/` | `Expr::Binary { op: "mul" \| "div" }` |
| `6` | Right (Prefix) | unary `-`, `~`, `not` | `Expr::Unary { op: "neg" \| "not" }` (folds `-0.0`/`-0` → `0.0`/`0`) |
| `7` | Right | `^` | `Expr::Binary { op: "pow" }` |

Key parser normalization invariants:
- **Registry-sole spelling authority**: Every infix, unary, and call spelling is resolved through `OperatorRegistry::resolve(spelling)` to its canonical `OperatorId`. Function-call spellings of elementwise binary/unary operators (e.g., `add(a, b)`, `pow(a, 2)`, `not(x)`, `neg(0.0)`) lower to the **exact same** `Expr::Binary` / `Expr::Unary` nodes as infix syntax, and variadic `and(a, b, c)` / `or(a, b, c)` fold left into binary chains.
- **Bracketed & unbracketed multi-regression normalization**: Operators in `{ts_multi_ols_*, ts_multi_wls_*, cs_regbetas}` normalize both bracketed covariate syntax `op(y, [x1, x2], trailing...)` and unbracketed syntax into a single canonical positional `Expr::Call { args }` layout (inserting explicit default integer literals for `min_samples = p + 1` or `min_obs = 30` and `add_intercept = 1`). Similarly, `cs_regresi(y, [x1, ...], min_obs)` lowers to `cs_regresi_min(y, min_obs, x1, ...)`.
- **SSA `Let` DAG sharing (`parse_program_raw`)**:
  - Statements of the form `name = expr` are rejected on duplicate `name` (strict SSA) or reserved keywords (`is_reserved_binding_name`) and recorded in `scope: Vec<(String, Arc<Expr>)>`.
  - Subsequent references to `name` push `Arc::clone(binding)` directly—creating a pointer-shared DAG edge rather than cloning the subtree.
  - All bindings wrap the body right-to-left into nested `Expr::Let { name, binding, body }`, followed by `reject_binding_field_collisions` and exact owner-aware `Expr::admit()`.
- **Pre-allocation budget projection**: While parsing call arguments, `pending_call_edges` tracks uncommitted child edges so an adversarial `f(1, 1, ..., 1)` call exceeding `MAX_PROGRAM_EDGES` fails **before** constructing the `Expr::Call` vector or `Arc<Expr>`.

### 1.4 Owner-Aware DAG Admission & `CheckedExpr` Closure Validation
`Expr::admit()` and `check_expression()` execute a single iterative DFS (`Enter` / `Exit` / `Activate` / `Deactivate` frames) enforcing:
1. **Acyclicity**: Any edge entering a pointer in `active_path` fails immediately (`ResourceLimit`).
2. **Scoped `Let` ownership**: A revisited pointer in `completed` is valid **if and only if** `active_binding_counts` holds a positive owner count from an enclosing `Expr::Let { binding, .. }` whose `body` is currently active. Unowned shared `Arc` graphs built manually outside `Let` are rejected.
3. **Binding/field collision check**: `subtree_field_basenames` propagates referenced field basenames bottom-up so even shared `Let` subtrees cannot silently shadow a data column with an active binding name.
4. **Post-order typing, frequency guardrail, and constant folding**:
   - Infers `NodeMeta { dtype: ValueType, frequency: Frequency, neutral: bool }`. Literal-only subtrees are frequency-`neutral` and do not force a grid; combining non-neutral `Q1` and `D1` operands without an explicit `Expr::Align` boundary fails closed with `FactorError::FrequencyGuardrail`.
   - `evaluate_parameter_literal()` iteratively constant-folds arithmetic parameter trees (`neg`, `add`, `sub`, `mul`, `div`, `pow`) using checked `i64` arithmetic when exact, validating `ConstructionDomain` (`PositiveWindowLiteral`, `ClosedUnitInterval`, `PositiveUnitInterval`, `NonnegativeFiniteParameter`, etc.) and cross-parameter constraints (e.g., `1 <= k <= w` for `ts_topk_mean`, `k >= 2` for `cs_qbucket`, `degree <= 12` for polynomial OLS, `p + q >= 1` and `p, q <= 12` for `ts_arma_resi`).
5. **Transitive operator closure (`expand_descriptor_closure`)**: Runs a 3-color iterative DFS over `OperatorContract::dependencies`, rejecting cycles or non-canonical dependency IDs and recording `(operator, operator_version, construction_schema_version, construction_fingerprint)` in sorted order on `CheckedExpr`.

---

## 2. Canonicalization Rope, Hashing & AST-to-Source Rendering (`ast`)

### 2.1 Zero-Blowup `CanonRope` & Streaming Byte Comparison
Naive string canonicalization of a pointer-shared `Let` DAG can exhibit $O(2^D)$ blowup when expanded inline, and sorting commutative operands by flattening intermediate strings causes $O(N^2)$ allocations. `alfars-expr` eliminates both via `CanonRope`:

```text
CanonRope(Arc<CanonRopeNode>)
 ├── Text(String)          # Atomic leaf / punctuation token
 └── Parts(Vec<CanonRope>) # O(1) structural concatenation sharing Arc sub-ropes
```

- **Iterative `canonical_iterative(root, emit_refs)`**:
  - Maintains `cache: HashMap<usize, CanonRope>` (keyed by node address) and `active_slots: HashMap<usize, Vec<usize>>` mapping active `Let` binding pointers to sequential 1-based alpha-invariant slot indices (`%1`, `%2`, ...).
  - Under `expr-canonical-v2` (`emit_refs = true`, default):
    - Inside a `Let` body, any reference to an active binding emits `ref(%k)` in $O(1)$ without re-expanding the binding's canonical string—guaranteeing $O(|V| + |E|)$ canonical string size and **alpha-renaming invariance** (`x = a + b; x * x` and `u = a + b; u * u` yield identical canonical text and identical `FactorKey`).
    - Unprefixed columns normalize to `col(1d:<name>)`.
  - Under `expr-canonical-v1` (`emit_refs = false`, historical replay only): omits `ref(%k)` and retains bare column prefixes.
- **Exact literal & commutative normalization**:
  - Integer literals with $|v| > 2^{53}$ emit `lit_int(v)` (preserving full 64-bit integer precision); smaller integers emit `lit(v as f64)`; floating `-0.0` normalizes to `0.0`.
  - Commutative operators `add` and `mul` (whether `Expr::Binary` or `Expr::Call`) compare their left and right `CanonRope`s lazily via `RopeBytes` (`rope_le(left, right)`), which streams UTF-8 bytes from a stack of `&CanonRope` nodes without allocating a temporary `String`, swapping `[0, 1]` whenever `left > right`.
  - Final flattening `root.flatten()` runs one iterative pre-order pass into a single `String`.

### 2.2 Deterministic Hashing via L0a `alfars-core`
Under ADR-010, all inline `sha2::Sha256` usage is removed from `alfars-expr`. `Expr::key()` and `CheckedExpr::key()` compute the semantic `FactorKey` strictly by streaming `canonical.as_bytes()` into L0a `alfars_core::codec::Sha256Sink` and formatting the 32-byte digest via `alfars_core::ids::Sha256Hex::from_bytes`. Because `canonical` is deterministic, alpha-invariant, and commutative-normalized, semantically identical DAGs always map to the same 64-character lowercase hex `FactorKey`.

### 2.3 Canonical Round-Trip Source Renderer (`Expr::render_source()`)
Replacing the incomplete external GP printer (`alfars-mine/src/gp.rs:653-692`, which only handled `Call`/`Column`/`Literal` and fell back to `.canonical()`—not valid DSL—for `Binary`/`Unary`/`Let`/`Conditional`), `Expr::render_source(&self) -> String` in `ast` renders any admitted `Expr` back to valid, re-parseable DSL source using an explicit heap worklist (`enum RenderAction`):

| `Expr` Variant | Rendered DSL Form | Round-Trip Invariant |
|---|---|---|
| `Literal(Boolean\|Integer\|Float\|Null)` | `true`/`false`, exact integer, finite float (with `.0` when integral so float type is preserved if needed), `null` | Re-parses to identical `Literal` |
| `Column(field)` | Canonical `<freq>:<name>` (e.g., `1d:close`) | Preserves exact frequency family |
| `VectorInput(name)` | `vec(<name>)` | Re-parses to `Expr::VectorInput` |
| `VectorReduce { expr, op }` | `<vec_reduce_name(op)>(<expr>)` | Matches parser dispatch table |
| `VectorIndex { expr, index }` | `vec_index(<expr>, <index>)` | Non-negative literal index |
| `Unary { op, expr }` | `<op>(<expr>)` (or `-<expr>` / `not <expr>` with precedence parentheses) | Call form avoids precedence ambiguity & shares infix AST |
| `Binary { left, op, right }` | Infix with minimal precedence-based parentheses (emitting `(` `)` only when child precedence $<$ parent precedence, or equal precedence on the non-associative/right child) — or canonical `<op>(<left>, <right>)` | Re-parses to identical `Expr::Binary` |
| `Call { name, args }` | `<name>(<arg0>, <arg1>, ...)` | Preserves exact normalized arity |
| `Let { name, binding, body }` | Tracks active binding pointer → `name` map; emits `<name> = <binding>; <body>` (emitting `<name>` at shared binding pointer occurrences inside `body`) | Preserves DAG sharing & alpha-equivalence |
| `Align { expr, rule, target }` | `align(<expr>, <rule_str(rule)>, <freq_str(target)>)` | Re-parses to identical `Expr::Align` |
| `GroupBy { expr, keys }` | `group_by(<expr>, <k0>, <k1>, ...)` | Preserves `Field` & `Frequency` keys |
| `Conditional { c, t, e }` | `if(<c>, <t>, <e>)` | Re-parses to identical `Expr::Conditional` |

**Round-trip correctness invariant**: For every `checked: CheckedExpr`, re-parsing `checked.normalized().render_source()` with `parse_checked_program` produces a `CheckedExpr` whose `canonical()` and `key()` match `checked` bit-for-bit.

---

## 3. DAG CSE, Live-Slot Frontier Reuse & Parallelism Determinism (`eval`)

### 3.1 Request-Local Pointer-Keyed DAG CSE & Frontier Eviction
`EvalEngine::eval_expression_with_cache::<true>` evaluates an admitted `Expr` DAG iteratively in deterministic left-to-right post-order (`Enter` / `Exit` frames) with **exact lifetime-bounded CSE**:

```mermaid
flowchart LR
    P1["Pass 1: remaining_consumers(root) — count demanded incoming edges per node pointer (Let traverses body only)"] --> P2["Pass 2: Post-order Worklist — cache keyed by node pointer"]
    P2 --> E1["On Enter(node): skip if node already in cache (CSE hit)"]
    E1 --> E2["On Exit(node): eval_node -> clear ..valid_from -> hygiene check -> cache.insert"]
    E2 --> E3["Frontier Release: decrement remaining[child] for each child; remove from cache when 0"]
```

- **Demand-driven `Let` semantics**: `evaluation_children(Expr::Let { body, .. })` yields **only `body`** (never `binding` directly). A `Let` binding is evaluated on its first demanded reference inside `body`, stored in `cache` under its allocation pointer `*const Expr`, reused in $O(1)$ (`Arc::clone`) by every subsequent reference, and dropped immediately after its final consumer finishes. Unused `Let` bindings incur zero compute and zero memory.
- **Zero-copy terminal unwrapping**: `terminal` strips outer `Let` wrappers and native `neg` chains; terminal scalar hygiene runs directly on `Arc::get_mut(panel)` before cache insertion, and `cache.clear()` runs prior to `Arc::try_unwrap(root)` so the root output matrix transfers ownership with zero clone copy.
- **Exact static live-slot bound (`scalar_cache_slots` & `estimate_memory`)**:
  - `scalar_cache_slots(&CheckedExpr)` simulates the exact `remaining_consumers` post-order worklist without allocating any tensors, recording `peak = max(|cached|)` across the entire evaluation schedule.
  - `estimate_memory` computes the conservative peak working set for a `(T × N)` panel:
    $$\text{live\_slots} = \min\!\big(\max(\text{scalar\_cache\_slots}, 1) + 1,\ \max(\text{unique\_nodes}, 1)\big)$$
    $$\text{estimated\_bytes} = \text{live\_slots} \cdot T \cdot N \cdot 8 + W_{\max} \cdot N \cdot 8$$
    where $+1$ accounts for one transient kernel output buffer and $W_{\max}$ is the maximum rolling window width across the AST.

### 3.2 Batched Multi-Expression Evaluation (`evaluate_batch` / `eval_many`)
When evaluating a cohort of expressions against the same market panel (e.g., `lab.factor.eval_many` / `eval_many_raw` invoking `EvalEngine::evaluate_batch` / `evaluate_raw_matrix`):
1. **Zero-copy shared panel carrier**: All expressions bind `PreparedEvalRequest::new_shared(..., Arc::clone(&shared_inputs), ...)` referencing one immutable `Arc<Vec<ExprInput>>` (and one prebuilt dense byte participation mask `Arc<Vec<u8>>` of size $T \cdot N$ instead of per-cell `BTreeSet::contains` lookups).
2. **Memory-budgeted concurrency**: The batch scheduler queries `engine.estimate_memory(&prepared)` for each expression and caps worker concurrency so $\text{retained\_base} + \text{worker\_overhead} + \max_j \text{job\_cost}_j \le \text{max\_task\_allocation\_bytes}$.
3. **Provenance invariance**: Every expression in a batch produces bit-for-bit identical values and projected `PanelVersion` fingerprints (`project_for_fields`) as evaluating that expression standalone.
4. **Cross-expression DAG sharing**: Within any multi-statement factor program (`parse_checked_program`), shared subexpressions bound via `Let` execute once; across independent expressions sharing identical canonical subtrees, canonical `FactorKey` identity enables higher-level memoization without altering `EvalEngine`'s stateless per-request determinism.

### 3.3 Rayon Parallelism Determinism Guarantees
Every Rayon parallel region inside `alfars-expr` satisfies **strict disjoint-output partitioning with zero cross-thread floating-point reductions**, making outputs 100% invariant to thread count and work-stealing schedule:

| Call Site | Threshold & Granularity | Partitioning Unit | Why Bit-Exact Across Thread Counts |
|---|---|---|---|
| Dense participation mask build (`eval.rs`) | $T \ge 16$ and $T \cdot N \ge 50{,}000$ | `par_chunks_mut(N)` (one date row per task) | Independent rows; deterministic `try_for_each` validation |
| Constant fill, column copy, string broadcast (`eval.rs`) | $T \cdot N \ge 131{,}072$; chunk `65_536` | Disjoint flat slices | Pure element copy/fill |
| Intermediate `Inf` hygiene scan (`eval.rs`) | Tail $\ge 131{,}072$; chunk `65_536` | `par_chunks().any(...)` | Pure boolean OR over `v.is_infinite()` |
| Elementwise binary/unary (`kernels.rs`) | $T \cdot N \ge 131{,}072$; chunk `65_536` | Disjoint cell chunks | Cell-independent scalar kernels |
| Pricing solvers (`kernels.rs`) | `4_096` (IV/YTM/IRR/DD), `8_192` (BSM/`t_cdf`), `16_384` (`norm_inv`), `512` (`tf_binomial_cb`) | Disjoint cell chunks (`256`–`4_096`) | Cell-independent pure L0 `alfars-finmath` calls |
| Cross-sectional rank (`panel_cs_rank`, `panel_cs_rank_pct`) | $T \cdot N \ge 100{,}000$ and $T \ge 8$ | `par_chunks_mut(N)` with thread-local scratch `Vec` | Independent date rows; deterministic total tie ordering |
| Column-blocked rolling ops (`eval_column_blocks`) | $T \cdot N \ge 50{,}000$ and `n_blocks >= 2` | `BLOCK = 64` disjoint instrument columns | Independent per-instrument series; ordered gather |

---

## 4. Registry-Driven Warmup Inference & Partition Boundary Slicing (`checked`, `eval/partition`)

### 4.1 Closed-Table Warmup Inference (`CheckedExpr::warmup_requirements`)
Baseline code duplicated warmup inference in two divergent places: a stale 6-operator prefix-guessing function in `alfars-lab/src/factor_library.rs:241-323` (`sma`, `ts_sma`, `ema`, `ts_ema_var`, `ts_ewm_mean`, `cumsum` — missing 16 recursive operators and failing on non-`ts_` windowed ops) and the authoritative closed-table pass in `crates/alfars-expr/src/eval_partition.rs:24-316`. ADR-010 unifies both into `CheckedExpr::warmup_requirements(&OperatorRegistry)` inside `checked`.

Given an executable `CheckedExpr`, the algorithm performs one iterative post-order pass over `evaluation_children(node)` propagating a 3-tuple `Support { lookback: usize, recursive: bool, cross_section: bool }`:

1. **Child merge**: For every node,
   $$\text{lookback} = \max_{c \in \text{children}} c.\text{lookback}, \quad \text{recursive} = \bigvee_c c.\text{recursive}, \quad \text{cross\_section} = \bigvee_c c.\text{cross\_section}$$
2. **Closed operator classification** (verified against `OperatorRegistry::platform()` descriptor and `OperatorSyntax`; unknown operators fail closed rather than guessing from a name prefix):

| Operator Class | Exact Operator Set | `extra` Lookback | Flags Set |
|---|---|---|---|
| **Recursive (21 operators)** | `sma`, `ema`, `ffill`, `ts_ema_var`, `ts_ewm_mean`, `cumsum`, `ts_streak`, `ts_cumprod`, `ts_cummax`, `ts_cummin`, `ts_expanding_mean`, `ts_expanding_std`, `ts_ema_dynamic`, `ts_ewm_var`, `ts_ewm_std`, `ts_ewm_cov`, `ts_ewm_beta`, `ts_ewm_alpha`, `ts_ewm_resid`, `volume_clock_vpin`, `resample_calendar` | `0` | `recursive = true` |
| **Lag / Difference (2)** | `ts_delay`, `ts_delta` | `w` (exact lag offset) | — |
| **Returns (1)** | `returns(x[, k])` | `k` if `args.len() > 1`, else `1` | — |
| **Bivariate / Univariate $R^2$ (1)** | `ts_rsquare(x, w)` / `ts_rsquare(y, x, w[, min])` | `w - 1` (`pos = 2` if `args.len() >= 3`, else `1`) | — |
| **Finite-Window TS (55)** | `ts_mean`, `ts_sum`, `ts_count`, `ts_std`, `ts_max`, `ts_min`, `ts_rank`, `ts_product`, `ts_decay_linear`, `ts_wma`, `ts_mad`, `ts_argmax`, `ts_argmin`, `ts_correlation`, `ts_cov`, `ts_ols_slope`, `ts_ols_intercept`, `ts_regbeta`, `ts_skew`, `ts_kurt`, `ts_mass_sum`, `ts_mass_selected`, `ts_quantile`, `ts_median`, `ts_slope`, `ts_resi`, `ts_regresi*`, `ts_regbeta{2,3}`, `ts_var`, `ts_zscore`, `ts_rankcorr`, `ts_cond_*`, `ts_topk_mean`, `ts_multi_{ols,wls}_*`, `ts_poly_*`, `ts_arma_resi`, `ts_hill`, `ts_gpd_gamma`, `ts_es`, `ts_mdd`, `ts_mdd_dur`, `ekop_pin_mle` | `w - 1` where `w` is read from the `OperatorDescriptor` arg with `name ∈ {"w", "window"}` and `ConstructionDomain::PositiveWindowLiteral` | — |
| **Windowed Cross-Sectional (3)** | `cs_mean_abs_tscorr`, `cs_topk_corr_mean`, `cs_topk_corr_csad` | `w - 1` (`args[1]`) | `cross_section = true` |
| **Stateless Cross-Sectional & Group (54)** | `cs_ols_*`, `cs_rank*`, `cs_count`, `cs_top_k`, `cs_scale`, `cs_zscore`, `cs_winsor*`, `cs_demean`, `cs_neutralize`, `cs_mean`, `cs_sum`, `cs_max`, `cs_min`, `cs_median`, `cs_std`, `cs_wmean`, `cs_cap_neu`, `cs_quantile`, `cs_qbucket`, `cs_regresi*`, `cs_regbeta*`, `cs_ind_cap_neu`, `cs_peer_wmean`, `group_*`, `crowd_contrast` | `0` | `cross_section = true` |
| **Elementwise, String & Pricing** | Arithmetic, comparisons, 3-valued logic, `where`, `clip`, `signed_power`, `cal_trading_days_between`, string predicates, `interp_curve`, all `alfars-finmath` pricing ops | `0` | — |

3. **Addition with overflow protection**: `support.lookback = support.lookback.checked_add(extra)?`.
4. **Warmup projection**:
   - `minimum_observations = root.lookback.checked_add(1)` (a window of width $w$ has lookback $w - 1$ and requires $w$ observations; a lag of $w$ has lookback $w$ and requires $w + 1$ observations).
   - `all_available_history = root.recursive`.

### 4.2 Bounded Partition Slicing (`eval/partition.rs`, `ScalarPartition`)
`ScalarPartition` evaluates large daily scalar panels in bounded RAM while guaranteeing **bit-exact equivalence** to whole-panel `evaluate_batch` (including identical error precedence):

```text
Regime A: Finite Lookback (all_history == false)         Regime B: Recursive, No CS (all_history == true)
  date_step  = date_block (default 128)                    date_step  = T (all dates)
  asset_step = N (all instruments)                         asset_step = asset_block (default 64)
  overlap    = max(root.lookback, min_obs - 1)             overlap    = 0
  Slice k covers rows [max(0, first - overlap), end)       Slice k covers cols [col, min(N, col + 64))
  Peak shape: (min(T, 128 + overlap), N)                   Peak shape: (T, min(N, 64))
```

- **Infeasible combination guard**: If `all_history && root.cross_section` (both full history and full cross-section are coupled), `ScalarPartition::new` fails closed with `FactorError::ResourceLimit` because neither axis can be sliced independently.
- **Per-node overlap scratch clearing (`valid_from`)**:
  - When evaluating a date slice with `row_offset = start > 0`, rows `0..valid_from` (where `valid_from = min(node_support.lookback, slice_rows)`) lack complete causal lookback for that intermediate node.
  - Immediately after `eval_node` produces a scalar intermediate (except `Expr::Let` aliases), rows `0..valid_from` are overwritten with `f64::NAN` **before** any parent operator (such as a cross-sectional kernel or hygiene check) observes them.
  - Under ADR-010 (`#![forbid(unsafe_code)]`), this clearing replaces `ndarray::s![..valid_from, ..]` with safe `slice_axis_mut(Axis(0), Slice::from(0..valid_from)).fill(f64::NAN)`.
  - Only rows `[first..end)` (`row - start` in local slice coordinates) are committed into the output `Array2<f64>`.
- **Node-major deterministic error ordering**:
  - Whole-panel evaluation executes node-by-node across the entire grid, checking CS participation floors before numerical output hygiene.
  - Partitioned evaluation tracks a monotonic per-slice node counter `progress: Cell<usize>` and retains the failure minimizing the lexicographic 4-tuple:
    $$\text{key} = (\text{progress},\ \text{phase},\ \text{first},\ \text{column}), \qquad \text{phase} = \mathbf{1}[\text{err is } \texttt{FactorError::Numerical}]$$
  - This guarantees that if two slices fail at different AST nodes or phases, `evaluate_partitioned` returns the **exact same** error as whole-panel `evaluate_batch`.

---

## 5. Explicit Non-Causal Label-Mode AST Guard & Rewriter (`parser`)

### 5.1 Failure Modes of Raw String Scanning
Baseline `crates/alfars-lab/src/strat_label.rs:36-256` relied on raw byte scans (`contains_call` + `split_top_level_args`) to reject or rewrite `fwd_ret(price, h)` and `fwd_ret_c2c(price, h)`. Raw byte scanning is fragile against `#` comments, quoted string literals, multiline continuations, and nested DSL syntax (such as bracketed regressor lists or scientific notation).

### 5.2 Causal Firewall & AST-Backed Rewriting Algorithm
ADR-010 replaces the raw scanner with a two-tier AST gate housed in `alfars-expr::parser`:

1. **Standard Causal Firewall (100% PIT-Safe Default)**:
   - `OperatorRegistry::platform()` **never** registers `fwd_ret` or `fwd_ret_c2c`.
   - Standard entry points (`parse_checked_expression`, `parse_checked_program`) therefore reject any non-comment, non-string call to `fwd_ret(...)` or `fwd_ret_c2c(...)` structurally during operator resolution, while never false-firing on strings or comments.
   - An explicit causal check helper inspects the parsed AST (or token stream respecting comments and strings) to emit a typed lookahead violation when callers require an explicit lookahead diagnostic rather than a generic `UnknownOperator`.

2. **Explicit Non-Causal Label-Mode Parser & Rewriter**:
   - Invoked **exclusively** by label-compilation callers (`alfars-lab/src/strat_label.rs`).
   - Runs the exact same bounded lexer (`MAX_SOURCE_BYTES`, `MAX_LEXICAL_TOKENS`) and explicit-stack Pratt parser (`MAX_PROGRAM_{NODES,EDGES,DEPTH}`), enabling a label-only recognition rule for exactly two forward primitives:

| Primitive | Semantic Definition | Settlement Date | `settlement_offset()` |
|---|---|---|---|
| `fwd_ret(price, h)` | $\text{price}_{t+h} / \text{price}_t - 1$ | $t + h$ | $h$ ($\text{required\_purge} \ge h$) |
| `fwd_ret_c2c(price, h)` | $\text{price}_t / \text{price}_{t-h} - 1$ | $t$ | $0$ ($\text{required\_purge} \ge 0$) |

   - **Iterative AST rewrite & validation pipeline**:
     1. Parse the label expression in label-mode into an admitted AST where `fwd_ret` / `fwd_ret_c2c` appear as structured `Expr::Call` nodes.
     2. Traverse the AST iteratively in deterministic left-to-right pre-order; for each `fwd_ret` / `fwd_ret_c2c` node:
        - Enforce arity `== 2`.
        - Evaluate argument 1 via `evaluate_parameter_literal` and require an exact integer horizon $h \ge 1$.
        - Verify argument 0 (`price_expr`) contains **zero** nested `fwd_ret` / `fwd_ret_c2c` nodes (fail closed on nesting).
        - Validate `price_expr` against `OperatorRegistry::platform()` via `registry.check_expr(...)` (guaranteeing the inner price formula itself is 100% causal).
        - Record `FwdRetNode { placeholder: format!("__alfars_fwd_ret_{idx}__"), kind, inner_expr, horizon }` and substitute the call node with `Expr::Column("1d:__alfars_fwd_ret_{idx}__")`.
     3. Validate the rewritten outer AST via `registry.check_expr(...)` (guaranteeing every surrounding cross-sectional or arithmetic transform on top of the forward returns is valid and causal).
     4. Derive the exact minimum walk-forward purge gap:
        $$\text{required\_purge\_sessions} = \max_{k}\ \text{settlement\_offset}(\text{node}_k)$$
        (or `0` when no forward nodes are present).

---

## 6. Complexity Summary

Let $B$ be source UTF-8 bytes, $L$ lexical tokens, $|V|$ unique AST nodes, $|E|$ AST edges, $T$ trading dates, $N$ instruments, $P$ peak live cache slots (`scalar_cache_slots`), and $W$ rolling window width.

| Stage / Operation | Time Complexity | Space Complexity | Bounded / Guarantee |
|---|---|---|---|
| `lex` + `collapse_redundant_parentheses` | $O(B + L)$ | $O(B + L)$ | $B \le 1\text{ MiB}$, $L \le 80{,}000$; fallible `try_reserve` |
| Explicit-stack Pratt `parse_expr` + `Expr::admit` | $O(L + |V| + |E|)$ | $O(|V| + |E|)$ | $|V| \le 10{,}000$, $|E| \le 40{,}000$, depth $\le 10{,}000$; $O(1)$ stack frames |
| `CanonRope` build, commutative compare & flatten | $O(|V| + |E| + |S_{\text{canon}}|)$ | $O(|V| + |S_{\text{canon}}|)$ | Lazy `RopeBytes`; alpha-invariant `ref(%k)` prevents $2^D$ blowup |
| `Expr::render_source()` | $O(|V| + |E| + |S_{\text{src}}|)$ | $O(|V| + |S_{\text{src}}|)$ | Iterative worklist; round-trip `FactorKey` identity |
| `CheckedExpr::warmup_requirements` | $O(|V| + |E|)$ | $O(|V|)$ | Closed registry table (21 recursive + finite-window + CS + elementwise) |
| `EvalEngine` DAG CSE + frontier release | $O\big(\sum_{v \in V} C_{\text{kernel}}(v)\big)$ | $O(P \cdot T \cdot N)$ | Each demanded `Let` evaluated once; dead bindings skipped |
| `evaluate_partitioned` (finite lookback) | $O\big(\lceil T / B_T \rceil \cdot \frac{B_T + \text{overlap}}{T} \cdot C_{\text{whole}}\big)$ | $O\big(P \cdot \min(T, B_T + \text{overlap}) \cdot N\big)$ | $B_T = 128$; bit-exact values & identical error ordering |
| `evaluate_partitioned` (recursive, no CS) | $O(C_{\text{whole}})$ | $O(P \cdot T \cdot \min(N, B_N))$ | $B_N = 64$; bit-exact values & identical error ordering |
| Label-mode AST parse & rewrite | $O(B + L + |V| + |E|)$ | $O(|V| + |E|)$ | Standard `parse_checked_*` stays 100% PIT-safe |
