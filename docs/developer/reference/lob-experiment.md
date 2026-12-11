# Experimental CN L2 reconstruction and matching

Algorithm specification v2 for the opt-in CN L2 reconstruction and matching profile.
Classification: financial correctness (lock-in class). This document is the
sole behavioral home of this opt-in experiment; the production Feed and
matching contracts are unchanged. New hypotheses require a new named profile.

## A-01. Decode, authority and numeric representation

The profile identifier is `cn-l2-assumptions-v2`. Every result embeds its full
rules, their authority class, and the input-member SHA-256 values. Preserve
raw NUL, space, empty string and ASCII zero separately in inventories.

Established definitions: SZ order 0=limit, 1=market, U=own-best; SZ trade
0=execution, C=cancel; queue 65=ask, 66=bid. Basis: published exchange order/trade protocol tables. SH A=add, D=cancel, S=status follows
the published exchange event taxonomy. Do not infer a vendor from column names.

Experimental assumptions:

- SH S/I = initialization/pre-open; S/O = opening-auction completion;
  S/J = closing-auction entry; S/C = close. They update diagnostic phase only;
  no status row clears the book or supplies liquidity. Unknown codes error.
- Quote flags and the trade file's ancillary order-code fields are metadata.
  NUL/space/empty mean unspecified for interpretation, with their raw bytes
  retained. SZ ancillary trade order-code 0 is reserved metadata. SH positive
  price/quantity trade rows with NUL record codes are executions, not cancels.
- Price is integer 1e-4 CNY; quantity is integer shares; time is HHMMSSmmm in
  Asia/Shanghai. Invalid dates, times, numbers and malformed headers error.
  Arithmetic uses checked integers, including notional; no float truncation.

## A-02. Order reconstruction and independent reconciliation

- SZ adds carry original order quantity. Executions consume both referenced
  orders; C rows consume the single nonzero referenced order as cancellation.
  Market orders remain tracked but do not invent resting price levels. Every
  own-best U order uses the already observed same-side best, including when
  its raw price is positive. Its raw price remains evidence, not its resting
  limit. With no observed same-side best it remains explicitly unpriced; do
  not invent liquidity or a cancellation to repair incomplete input. Record
  raw and derived prices. SZSE's own-best definition is the external reference.
- SH A quantity is the post-aggression resting remainder during continuous
  trading. Continuous trades consume the passive order selected by B/S; the
  absent aggressive reference is separately counted, not invented. Auction
  and pre-open A rows carry original quantity; auction trades consume both
  references. Opening auction prints are classified in [09:25,09:30); closing
  auction prints in [15:00,15:01) only for dates/venues with a closing auction.
  Trades outside continuous or these auction windows are reported unsupported
  and do not mutate reconstruction. D quantity is canceled quantity. A sensitivity
  run interprets D quantity as post-cancel remainder and reports the difference.
- Native replay uses timestamps, then SZ numeric order/trade identifiers as a
  tentative same-time ordering. For SH, start with trades before order
  messages at equal timestamps, but enforce a known resting-add dependency:
  when a required passive reference (both references in an auction) has not
  been seen and its genuine A row exists in the current timestamp group,
  advance the order-file head until that add has been observed. Preserve
  both source-file orders; never pull an add from a later timestamp or invent
  an absent add. Entire-member membership is used only for this same-group
  dependency test and the A-06 diagnostics. Count dependency deferrals.
  Preserve per-file order and count ambiguous cross-file groups.
  Dependency deferrals apply only to default and cancel-remaining replay.
  Sensitivity runs use literal orders-first and trades-first at tied timestamps
  without dependency deferrals, preserving their counterfactual meaning. None
  of these orderings claims to be an exchange channel/business sequence.
- Missing adds, duplicate adds, negative remainder, side/price conflicts and
  over-consumption are explicit findings with bounded source-row examples.
  Never synthesize a missing order. Retain the first add for an ID and ignore
  later duplicates while reporting them. A side conflict or a continuous
  passive-limit price conflict skips that consume and records the full
  unapplied quantity; auction clearing prices need not equal the limit.
  Apply at most available quantity and report
  the unapplied deficit separately; conservation accounts only applied facts.
- Native book and snapshot book are separate states. Snapshot comparisons do
  not repair the native book. Compare exact ordered top ten at eligible quote
  boundaries after same-time source events; report exact-match rates, quantity
  discrepancies, timing ambiguity and first differences, not a tolerance pass.
  Missing order files (2017 SH) produce `unavailable`, not an empty-book success.
- Continuous comparison/matching windows are 09:30-11:30 and 13:00-14:57;
  2017 SH runs to 15:00 because its closing-auction regime differs. Boundaries
  use half-open intervals. Auction snapshots remain evidence, not executable
  continuous liquidity. Unresolved phase flags never override those windows.

## A-03. Stateful snapshot matching

For matching, reuse the existing T4 integer `PortfolioLevelBook` replacement
and sweep kernel; raw trades do not mutate this snapshot book. Validate an
entire quote before replacing it. Invalid/crossed/empty/one-sided snapshots preserve the
prior state and do not trigger fills. Each valid replacement provides one new
visible-liquidity budget; each fill reduces that budget once.

The experimental target driver accepts signed integer absolute holdings,
an activation timestamp and an idempotency key. It computes target minus its
actual filled position, carries residual between quotes, and exposes terminal
residual at session end. Repeating the same command is idempotent; a conflicting
payload under the same key errors before mutation. A changed target supersedes
the prior residual and recomputes from actual position. Empty input leaves
pending targets unchanged. Market events precede new targets at the same time.
Commands cannot execute against an earlier event or beyond the replay watermark.
At each quote timestamp, existing residual sweeps before newly activating
targets. New targets at that timestamp may consume only the same quote's local
remainder; targets at other timestamps wait for the next valid quote. A rejected
quote enables no fill, including for same-time new targets. An identical quote
payload repeated at the same timestamp is diagnosed and supplies no new budget.

The diagnostic command stream is derived deterministically from genuine source
order records (continuous positive-price limit/add rows): B requests +quantity
and S requests -quantity as an absolute target. These are explicitly labeled
test commands, not claims about an exchange participant's holdings. Use an explicit positive command budget per case. This arithmetic harness reports signed position, signed fill
notional and residual, not a production cash account, fees, T+1 eligibility or
portfolio returns. Test both sides and multi-quote carry using those real inputs.

## A-04. Bounded deterministic processing

Selection rationale: independent order reconstruction can falsify the provider
hypotheses without snapshot repairs concealing defects. Reusing the accepted
T4 book isolates the new target lifecycle from price-level sweep mechanics.
Bounded, single-case processing makes source evidence and memory costs visible.

Complexity: parsing O(rows), replay O(events log orders + events log levels),
sorting O(events log events), working memory O(selected rows + open orders).
Process one instrument/date at a time. Bound decompressed bytes, rows per member, diagnostic examples per category,
and directory inventory through explicit positive limits. Exceeding input
limits is an error; diagnostic counters stay exact after their example cap.
Factory defaults live in code and the phase plan, outside locked semantics. No full
archive extraction, hidden fallback, or global mutable replay state.

## A-05. Snapshot cutoff evidence and bounded prefix reconciliation

Read quote cumulative execution count and cumulative volume as distinct
unsigned facts; existing quote volume remains interval volume. Enumerate genuine
executions in source-file order (exclude SZ C cancellations), and form checked
prefix volume sums. For every quote, require its count to be in range and its
volume to equal that exact prefix before admitting it to timing diagnostics.
Record invalid metadata separately; do not use it to choose a cutoff. The
native state and the matching state never borrow quote liquidity or event times.

Keep A-02's literal-timestamp comparison and exact rate unchanged as a named
measurement. Add a separate counter-derived fixed-offset diagnostic. Within
the explicit hypothesis interval [0,1000) milliseconds, intersect all valid
quote constraints: the last included execution time is at most quote time plus
offset, and the first excluded execution time is strictly greater. Missing
included/excluded endpoints impose no respective bound. The interval is integer
milliseconds, lower inclusive and upper exclusive. Invalid counter metadata
disables this case-wide calibration. If the intersection is nonempty, select
its lower endpoint before inspecting depth, replay the same native events and
compare exact top ten at those shifted boundaries. Emit the feasible interval,
chosen endpoint, counter agreement and exact-depth counts. An empty intersection
means no common offset; never optimize an offset against depth or hard-code an
observed date-specific lag as an exchange rule.

Calibration uses all raw quotes, including non-continuous rows, and requires
all of their cumulative facts to be valid. Depth comparisons use only A-02's
continuous-window quotes whose complete depth passes the same validation as
literal comparison. Prefix comparison further requires valid cumulative facts
for that row. Count invalid metadata and invalid depth separately. Zero
comparable native quotes never implies success; absent order products make
both native timing audits unavailable while independent counter validation
may remain available. Counter-aligned exact-depth and exact-counter totals
are separate measurements, with a joint count requiring both.

Also audit event-prefix compatibility inside each quote's labeled second.
Enumerate the deterministic native replay prefixes; retain genuine event order,
the current cumulative execution count/volume and the independently computed
top ten. A prefix is temporally eligible if its last event is before quote time
plus 1000 ms and its next event is at or after quote time. At equal rounded
event timestamps, distinct logical prefixes remain candidates, not unique
sub-millisecond times. Require both cumulative facts and all depth values to
match exactly. This is an existence comparison against independent snapshots,
not a choice of event ordering, a book repair or an inferred publication time.
Emit counts for compatible, ambiguous and unmatched quotes, and bounded source
row/prefix certificates. Do not relabel prefix compatibility as exact point-time
reconstruction, and do not use selected prefixes to drive matching.

Raw execution counters advance on every genuine execution, regardless of
whether its native consume is missing, unsupported, conflicting or partially
applied. A logical prefix is identified by the pair of processed order/trade
row counts. Compatible includes ambiguous: ambiguity means more than one
distinct matching head pair, not merely more than one equal depth value.
The initial empty state has no previous endpoint; the terminal state has no
next endpoint. Treat these missing endpoints as unbounded only for temporal
eligibility, still requiring the real counters and a valid complete depth.
Visit each distinct head pair once. Charge one work unit for every candidate
quote/prefix pair admitted by valid metadata, time and count indexes, before
the exact depth comparison; exhausting the budget errors rather than silently
dropping evidence. The global cap cannot be evaded by repeated mismatches.

The fixed-offset and prefix audits are offline evidence only: source timestamps,
literal replay metrics, diagnostic target activation and matching visibility
remain unchanged. Snapshot labels demonstrably do not specify a precise cutoff
against event timestamps; the corpus has no trusted receipt-time field. This
batch makes no claim of production visibility/latency fidelity. In particular,
the existing matching experiment is not promoted by successful reconstruction
diagnostics. The main reconstruction_consistent flag remains the literal A-02
criterion, with separate flags/counts for these timing-conditioned comparisons.

Index eligible quotes by execution count and time; process native prefix states
incrementally. A positive work budget bounds the number of quote/prefix candidate
comparisons and errors before partial report publication when exhausted. Numeric
prefix sums and shifted boundaries are checked. Complexity is O(E log L +
E log Q + 10K), where E is source events, L price levels, Q quotes and K admitted
candidate comparisons; memory is O(orders + Q + bounded examples). A fixed-offset
audit may replay events once more with the same source and native rules. No
unbounded list of complete historical book states is required.

## A-06. Missing-add coverage classification

Index genuine add IDs from the entire selected order member, with row/time.
Whenever a required execution or cancel reference is absent from current native
state, retain the existing missing-reference finding and classify it as absent
from the entire add member, present later at this timestamp, present at a later
timestamp, or present earlier but unavailable to state. Count occurrences,
unapplied quantities and distinct IDs separately for executions/cancellations;
retain bounded examples with the actual add row/time when present. This does
not create or backfill an order. Missing-source coverage and temporal ordering
remain distinct. An absent order product remains unavailable, not a zero-miss
case. Globally interspersed ID/time brackets are diagnostic evidence, not proof
of the provider's transport failure mechanism.
No observed missing required reference and compatible top-ten depth do not
certify complete order flow: an omitted deep order that neither executes nor
receives a cancellation may remain unobservable to both checks.

## Correctness verification

Reference: the three immutable user-supplied archives and their independent
snapshot/trade/order products are external-provenance correctness candidates.
Reported historical mappings are documentary anchors. Newly inferred flags,
same-time ordering and same-author test assertions are experimental assumptions
or internal regression/lower-bound anchors, never exchange correctness anchors.
SZSE's published own-best definition independently supports ignoring a raw
price as a resting limit for U. Timing offsets are constraints inferred from
independent cumulative execution facts, not vendor timestamp certification.

Invariants: raw row conservation; per-order added = applied executions + applied
cancellations + remaining; no negative displayed depth; missing references never
create liquidity; matching requested delta = fills + residual or explicit
superseded residual; cumulative signed position equals signed fills; fill
quantity never exceeds visible remaining depth; price/quantity stay integer;
identical inputs/profile produce identical semantic report digests; source and
account instances do not share state.
Timing audits never mutate native state, source time or matching outcomes;
changing depth cannot change a counter-derived offset. Whole-file missing IDs
are not classified as merely late, and metadata counts exclude cancellations.

Tolerance: zero for integer prices, quantities, identifiers, timestamps and
conservation. Snapshot mismatches are measured exactly and not masked by a
percentage tolerance. No profitability or statistical fit is an acceptance gate.

Edge cases: absent 2017 SH orders; late 2026 SZ order coverage; orphan 2026 SH
cancels; NUL/space/empty code changes; unpriced market/own-best orders; incomplete
queue depth; auction transitions; equal-time ambiguity; canceled/unfilled
residual; partial levels; duplicate idempotency key; invalid quote; one-sided
book; unknown codes; truncated/corrupt archive; oversized member; empty selection.
Additional v2 boundaries: positive-price U, same-time passive-add dependencies,
an unknown add outside the current time group, impossible cumulative prefixes,
no universal offset, multiple compatible event prefixes, exhausted comparison
budget, and truncated/interspersed order coverage with complete trade products.

Golden fixed input: unmodified 2017-01-06 000001.SZ order CSV line 2520
(data row 2519), time 09:30:00.020, exchange order 197885, sell 400 shares.
Run that one genuine order as an isolated target command from position zero.
The preceding quote (CSV line 66, 09:30:00) cannot execute it. The next quote
(CSV line 67, 09:30:03) has bid 91600 x 206700 and ask 91700 x 106329.
Expected first fill: sell 400 at 91600, signed position -400, residual 0,
best-bid remaining 206300, signed tick-notional -36640000. Persist these
fixed expectations as a regression JSON; do not regenerate them from code.
Quote member SHA-256: 0434d6d098858eee2ced8d70b1428a76f7dde20101d8b9dc303915e16cdf6a63.
Order member SHA-256: fc4abcde4be24dbe59602bb8e13f913223f49ac80a4bd3aab89982b4547834c9.
The independent reviewer read these raw rows and recomputed the fill. Golden
outputs are internal regression/lower-bound anchors; raw source rows are
external-provenance anchors. Full-case semantic digests and lifecycle totals
are additional regression anchors. One-sided quotes are invalid under the
reused kernel and are not silently admitted.

Additional v2 genuine-source regression anchors:

- 2017 SZ order data row 9010, ID 3708803, U/B 3000, raw 100900 at
  10:31:36.910, must derive 91200; trade row 5416 at 10:35:48.750 executes
  that genuine order's 3000 at 91200. Count constraints yield [10,20) ms;
  chosen 10 ms yields 4626/4626 eligible exact depth/cumulative comparisons.
- 2025 SZ order 9635, ID 5019934, U/S 1200, raw 126300, must derive 114700.
  Order 47677, ID 28110381, U/S 2400 at 13:01:35.180, must derive 114200:
  orders 47675/47676 and trades 38841/38842 at that same timestamp have
  already exhausted their transient 114100 level under numeric ordering.
  Genuine trade rows 39909/39910/39912 later consume this passive ask at
  114200, with quantities 36 + 300 + 2064 = 2400, independently confirming
  the derived price. Count constraints yield [140,150) ms; chosen 140 ms
  yields 4738/4738.
- 2025 SH order row 3120 adds ID 458521, S 500 at 123300; trade row 187
  consumes 200 from that passive reference at the identical 09:30:06.150.
  The dependency must not become a missing-add finding. Quote 182 is labeled
  09:30:01 but includes executions 148/149 at 09:30:01.810: count 149,
  volume 216200. It has no common fixed-offset calibration over the full
  day, but all 4733 eligible quotes have depth/count/volume-compatible native
  prefixes in their labeled seconds. Compatibility does not identify a
  unique receipt time or validate the vendor's clock.
- 2026 SZ has 5041 execution references and 3318 cancel references absent
  from its entire order file (5906 distinct IDs in their union). 2026 SH has
  885 execution and 299 cancel references wholly absent (823 distinct union);
  172 additional v1 execution misses have genuine same-time adds. The v2
  dependency removes only the latter. These missing products must remain
  explicit and must not become reconstructed liquidity.

These measured expectations are fixed internal regression/lower-bound anchors;
the source hashes/rows and quote/execution products are independently checkable.
Retain the v1 submitted results and existing matching goldens unchanged.

External-reference candidates (resolvable; provider identity unverified):

- SSEInfo stock historical interface v1.1.2, section 3.2.2.5/table 3-12:
  https://www.sseinfo.com/services/assortment/document/interface/c/10747485/files/d054de0ac2094787959b1b32b65ec24a.pdf
- SSEInfo competitive L2 interface v2.0.9, sections 4.3/4.4 (post-aggression
  remainder and merged-event publication ordering):
  https://www.sseinfo.com/services/assortment/document/interface/c/10747483/files/a4de433d5dda438c9cafd7fa6ed15cde.pdf
- Public raw-field dictionary (comparison only):
  https://t.meoz.cn/docs/query/history/level2/order-history
- Existing accepted T4 snapshot/incremental semantics: `alfars-executor::legacy::portfolio_t4` (`PortfolioLevelBook` snapshot replacement & price-level sweep).
- SZSE own-best order definition (2009 investor education, applicable concept
  independently predating these samples):
  https://investor.szse.cn/institute/video/classroom/operation/t20090206_537349.html
- SZSE trading rules (2023), section 3.3.4:
  https://docs.static.szse.cn/www/lawrules/rule/trade/W020230217564423808793.pdf

Mechanization: invariants, profile identity, bounds and counts are recomputed by
the CLI/tests. The meaning of provider-specific statuses is non-mechanizable
without an external dictionary; this experiment reports that uncertainty.

## A-07. Stateful finite-source native replay

Stateful finite-source native order-book replay contract (`alfars-executor::legacy::lob_experiment::OrderBookReplay`).
OrderBookReplay borrows one immutable validated CorpusCase for its lifetime.
Its venue/date and source member identities cannot change. The profile remains
cn-l2-assumptions-v2: A-01/A-02 interpretations are retained. No archive I/O,
live timestamp-group completeness claim or provider certification is added.

One shared native mutation/cursor implementation serves both this core and
the existing default/sensitivity/offline timing collectors. Keep all A-02
per-file ordering and same-time dependency rules, every U provenance record,
raw execution counters, and A-06 full-member membership diagnostics. The full
finite input can establish membership, but future records never supply early
liquidity; only a genuine add in the currently processed timestamp group may
satisfy a same-time dependency. A-05 inferred offsets remain offline audit only.

An advance closes all native event and quote groups at or before its requested
Timestamp. Native events at a quote's literal timestamp precede comparison.
Preserve each file's ordering; no step may split an equal-time group. Repeated
equal advances are no-ops. A regressing or beyond-source-watermark advance
rejects before any mutation. The source watermark is the maximum timestamp of
Quote/Order/Trade rows; Queue rows are provenance only. An earlier-than-first
event advance is allowed and yields an empty, unverified view. Finish consumes
the handle, drains through the source watermark and returns the same default
ReconstructionReport as the accepted batch path. Caller partitions cannot
change outputs or duplicate an audit prefix visit. Private sensitivity/audit
entry points retain their existing variant and cutoff parameters.

Each successful view binds its requested frontier, last genuine native event,
processed row counts, raw execution counters, ordered top-ten integer depth,
profile and selection. Quality is independent of displayed depth. With no order
product status is Unavailable; processed native row counts remain zero and no
source events are applied. Finish retains the accepted unavailable report.
Otherwise status begins Unverified.
An observed native consistency violation or an unpriced own-best order makes
status KnownIncomplete and it remains so for that instance. Market orders
without a resting price are accounted separately and do not alone establish
missing flow. Unpriced remaining quantity and unapplied event quantity remain
visible. Literal snapshot compared/exact counts remain separate: a cutoff
disagreement does not establish a missing add. Neither zero findings nor exact
snapshots promote Unverified to exchange-complete. No Complete status exists.

observed_violations equals the consumed prefix's consistency_violations:
one per duplicate_add, invalid_add, invalid_add_price, missing_cancel_add,
missing_execution_add, side_conflict, price_conflict, over_consumption,
unsupported_trade_time or numeric_ordering_conflict finding (and
cancel_remainder_exceeds_order only for the private sensitivity variant).
unapplied_quantity is the checked sum of requested minus applied quantity
across those findings, not the separate missing-add coverage breakdown.
Each independently failed SZ ask/bid reference counts separately, so these
quantities are order-reference deficits, not unique market execution volume.
Derived-price, unpriced-order and expected-absent-aggressor diagnostics add no
violation or deficit. Unpriced remaining quantity is current remaining quantity
of all admitted orders with no observed resting price, including market orders.
source_exhausted means the requested frontier reached the maximum selected
Quote/Order/Trade timestamp, including for unavailable 2017 SH; it certifies
only finite-source frontier exhaustion, never exchange completeness.

Caller validation errors leave the instance unchanged. Checked arithmetic or
processing failure poisons the instance: subsequent advance, view and finish
return errors, and no partial successful report is published. Provenance and
assumptions remain inspectable after failure. Finish consumes the instance,
so post-finish mutation is unavailable by ownership.

Selection rationale: preserve the independently checked v2 kernel and add
explicit lifecycle/quality, instead of independently reimplementing events.
Complexity: ordered maps retain O(N) order/index state and O(L) levels; event
mutation is O(log N + log L), depth retrieval O(10), with bounded examples and
exhaustive U evidence O(U). Whole-input admission/indexing is O(N log N).
Quality quantity counters must be maintained incrementally or recomputed only
at finish, not by scanning every retained order on each advance.

## A-08. Stateful snapshot target matching

Stateful displayed-depth snapshot target matching contract (`alfars-executor::legacy::lob_experiment::SnapshotMatchEngine`).
SnapshotMatchEngine borrows the same finite Data representation and uses only
genuine Quote rows for liquidity. Native state and inferred timing offsets do
not alter its execution visibility. It shares the accepted integer
PortfolioLevelBook replacement/sweep and A-03 target lifecycle implementation.
The model is explicit displayed-depth snapshot matching, with no passive queue
position, account/cash, fees, T+1, returns or complete auction-flow assertion.

Submit retains a caller's absolute signed TargetCommand, bounded by the raw
submission command budget (duplicates count, as in the existing adapter).
Check budget, nonempty key, source-end bound, duplicate identity and scheduling
before mutation. An already-admitted identical key increments the duplicate
and submission counters without a new activation/fill, including redelivery
after its timestamp. A conflicting payload errors unchanged. A new key at or
before the last closed watermark rejects unchanged. Before the first advance,
commands may be submitted in any time order; stable submission order breaks
equal-time ties. Targets before the first market event are allowed but supply
no liquidity. Target timestamps after the source watermark reject.

Advance is monotone, inclusive and closes complete quote timestamp groups.
Before a group activate queued targets earlier than that group, without stale
fills. Process all its genuine quote rows in file order using A-03 duplicate,
invalid/noncontinuous and carry rules, then activate same-time targets. Those
targets share only the final executable quote's remaining liquidity budget.
After the last group in an advance, activate remaining targets through its
watermark without executing against cached depth. Equal-watermark advances
have no effects. Count carried quote boundaries once per eligible executable
source group, not per caller advance. This yields exact batch/partition parity.

Current view reports actual integer position/notional, the active target and
residual (active is not terminal), source quote progress and diagnostic counts.
When a target is fulfilled (including an initially zero delta), active_target
and residual_quantity are both None; only an outstanding target yields Some.
Successful fill access exposes only already processed facts, each retaining
its source quote row/time and visible-level budget before/after. Finish drains
to the maximum Quote/Order/Trade source timestamp, processes tail commands,
terminalizes any residual and returns the accepted MatchingReport. No same-time
quote can arrive after its closure because the finite borrowed source contains
the complete selected group; this is not an online transport guarantee.

All deterministic caller rejections precede mutation. Processing, arithmetic
or max_fills exhaustion poisons the engine, suppressing further view/fill/
advance/finish success rather than exposing partially updated execution. The
existing batch wrapper validates its complete commands before replay and then
uses this engine; its output schema and accepted quantities/prices stay exact.

Complexity: O(Q*L + C log C + F), with L<=20 total displayed snapshot levels,
C submitted commands and F fills. Retained queues/keys/outcomes are bounded by
command_budget, fills by max_fills, and source rows by max_source_rows. No
whole report clone per quote is required. Arithmetic stays i64/u64/i128 and
checked; never change overflow into a clamp or silently drop excess output.

## A-09. Core admission, provenance and correctness anchors

Core admission, provenance, and resource-limit contract (`alfars-executor::legacy::lob_experiment::EngineLimits`).
EngineLimits fields are positive. max_source_rows counts every Quote, Order,
Trade and Queue row retained by the selected CorpusCase, using checked sums;
admission rejects before new engine state allocation when exceeded. Existing
Data byte/member limits still govern archive reading. Constructors validate
the reviewed date/venue/code/time-order profile using the shared validation;
they must not sort a regressing source into apparent correctness. Validate
UTC timestamp coherence with the selected date and local time_ms, genuine
one-based row identity, and the member/row provenance shape before replay.
Public constructors require exact member/product row counts and contiguous
one-based ordinals; member paths, hashes and code inventories stay original.
Executor checks this structure, not raw-byte authenticity (Data owns decoding
and hashing). The legacy diagnostic adapter retains its existing genuine
prefix and identical quote-redelivery controls through private admission;
it shares the same matching kernel and does not expose these controlled inputs
as a public full-member engine. Original member evidence is never rewritten.
Its private row/fill limits are checked bounds derived from the complete input,
so introducing core factory defaults does not reduce the old batch capability.
Factory limit values live in code, not this locked algorithm.

Expose the source selection, venue and original MemberEvidence values and an
explicit assumptions manifest. Distinguish established documented codes from
data-derived interpretations and provisional phase/metadata meanings. Preserve
integer 1e-4 CNY and shares and original UTC timestamps derived from exchange
local labels; source_sequence_available, receipt_time_available and
provider_confirmed remain false for this corpus. Cumulative execution counts
are not order-book sequence numbers. Do not invent source hashes, receipt
timestamps, missing orders, or snapshot repairs. New dates/profiles remain a
future reviewed extension, not an implicit generalization from these samples.

Reference: Data-owned full selected members of all three supplied archives,
the 19 pinned member identities, and the raw witnesses in the accepted v2
causal findings. Quote/order/trade products are external-provenance correctness
candidates. The immutable v2 native/timing results and v1 matching payloads
are internal regression/lower-bound anchors; parity alone is not correctness.
No duplicate kernel may be introduced to make its own parity test pass.

Invariants: exact per-order and aggregate quantity conservation; no negative
level/residual budget; same-source and same-time group identity; no fill before
its source quote or command; no double use of displayed liquidity; identical
batch and stepped outputs; explicit unavailable/incomplete native quality;
rejected inputs do not alter admitted state; poisoned state cannot succeed.
Tolerance is zero for all integer facts and serialized legacy outcome fields.

Genuine edges: 2017 SH missing product; 2026 SZ first cancellation ID40 and
SH passive ID517375; 2025 SH same-time add ID458521; SZ U rows9010/9635/47677;
real SH carried residual across quotes339/340; duplicate genuine commands and
quotes; reordered invocations of genuine timestamps; real source prefixes;
small positive resource budgets; initialization, equal advance, finish and
multiple independent symbol/date sessions. Invocation controls may alter
command keys or bounds but must not fabricate market rows/prices/quantities.

Golden anchors: existing `py-alfars/tests/golden/lob_reconstruction_v2.json` and
`py-alfars/tests/golden/lob_assumptions_v1.json` remain unchanged; tests compare complete
new-core results with the immutable accepted result payloads. The new CLI
records assumptions, source identity, final quality and exact matching facts
for all six cases, without automatically promoting source capability.
