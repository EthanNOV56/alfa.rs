//! Primary OHLCV presence masking, inline dynamic universe planning & channel
//! injection, cascading PIT participation chains, and universe statistics.

use std::collections::BTreeSet;
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::Frequency;
use alfars_data::{FieldName, Panel, catalog_frequency_label};
use alfars_expr::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_program};

use super::types::{
    RawFactorMatrixManyOutput, RawFactorMatrixOutput, UniverseStatsOutput, union_field_name,
};
use crate::data::data_env::{materialize_dataset_columns_on_demand, research_panel_query};
use crate::data::panel_assembly::{
    FactorPanelAssembly, assemble_factor_panel, resolve_factor_panel_inputs_key,
};
use crate::error::LabError;
use crate::session::{AlfarsLab, resolve_symbols};

const INLINE_UNIV_PREFIX: &str = "__univ__";

const PRIMARY_OHLCV_FIELDS: &[&str] = &[
    "close", "open", "high", "low", "vol", "volume", "amount", "turnover",
];

/// Compute output-boundary primary-row existence mask (`AF-142`) for a D1 panel.
///
/// Returns `Ok(Some(present))` (length `n_dates * n_instr`) whenever the D1 dataset
/// schema defines at least one standard primary OHLCV field (`close`, `open`,
/// `high`, `low`, `vol`, `volume`, `amount`, `turnover`), where `present[idx]` is
/// `true` iff at least one primary OHLCV anchor or physical D1 bar field is finite
/// at `(date, instrument)`.
///
/// Returns `Ok(None)` for non-D1 panels (e.g., `Q1`) or purely synthetic custom-only
/// panels that define no standard OHLCV columns so synthetic fixtures preserve full
/// IEEE semantics without masking.
pub(super) fn compute_primary_row_presence(
    lab: &mut AlfarsLab,
    panel: &Panel,
    frequency: Frequency,
    market: &str,
    research_ctx: alfars_core::time::ResearchCtx,
    budget: Option<u64>,
) -> Result<Option<Vec<bool>>, LabError> {
    if frequency != Frequency::D1 {
        return Ok(None);
    }
    let dates = panel.dates();
    let instruments = panel.instruments();
    let n_dates = dates.len();
    let n_instr = instruments.len();
    let total_cells = n_dates.saturating_mul(n_instr);
    if total_cells == 0 {
        return Ok(None);
    }

    let Some(env) = lab.data_env_mut() else {
        return Ok(None);
    };
    let Some(ds_name) = env.env.routes.get("1d").cloned() else {
        return Ok(None);
    };
    let Ok(dataset) = env.env.registry.resolve(&ds_name) else {
        return Ok(None);
    };
    let Ok(meta) = env.env.registry.panel_metadata(&dataset) else {
        return Ok(None);
    };
    let Some(anchor) = PRIMARY_OHLCV_FIELDS
        .iter()
        .copied()
        .find(|&f| meta.contract.fields.iter().any(|cf| cf.name.as_str() == f))
    else {
        return Ok(None);
    };

    let mut present = vec![false; total_cells];
    let mut panel_has_anchor = false;
    let mut panel_has_any_primary = false;

    for (ch_idx, field) in panel.fields().iter().enumerate() {
        let raw_name = field.as_str();
        if raw_name.starts_with("1q:") {
            continue;
        }
        let bare = union_field_name(field);
        if bare.ends_with("_asof") || bare.starts_with(INLINE_UNIV_PREFIX) {
            continue;
        }
        if bare == anchor {
            panel_has_anchor = true;
        }
        if PRIMARY_OHLCV_FIELDS.contains(&bare.as_str()) {
            panel_has_any_primary = true;
        }
        if let Ok(vals) = panel.core.channel_values(ch_idx) {
            for (dst, &v) in present.iter_mut().zip(vals.iter()) {
                if v.is_finite() {
                    *dst = true;
                }
            }
        }
    }

    if !panel_has_anchor {
        let window = alfars_core::time::DateRange::new(
            alfars_core::time::Date::from_days(dates[0].days() as u32),
            alfars_core::time::Date::from_days(dates[n_dates - 1].days() as u32),
        )
        .ok_or_else(|| LabError::Internal("primary-presence window invalid".into()))?;
        let mat_res = materialize_dataset_columns_on_demand(
            env,
            &ds_name,
            window,
            &[anchor.to_string()],
            None,
            budget,
            None,
        );
        match mat_res {
            Ok(_) => {
                if let (Ok(calendar), Ok((as_of, ctx))) =
                    (env.env.bound_calendar(), research_panel_query(research_ctx))
                {
                    let fields = vec![FieldName::new(anchor)];
                    let inputs: Vec<alfars_data::PanelInput> = instruments
                        .iter()
                        .map(|inst| alfars_data::PanelInput::new(dataset, *inst, fields.clone()))
                        .collect();
                    if let Ok(spec) = alfars_data::PanelSpec::try_new(
                        &env.env.registry,
                        &env.env.symbol_ids,
                        market.to_string(),
                        inputs,
                        fields,
                        window,
                        as_of,
                        Frequency::D1,
                        None,
                        alfars_data::Usage::Research,
                        alfars_data::PanelPriceBasis::Raw,
                    ) {
                        match env.factor_panel(&ctx, &calendar, &spec, budget) {
                            Ok(anchor_panel) => {
                                if anchor_panel.dates() == dates
                                    && anchor_panel.instruments() == instruments
                                    && let Ok(vals) = anchor_panel.core().channel_values(0)
                                {
                                    for (dst, &v) in present.iter_mut().zip(vals.iter()) {
                                        if v.is_finite() {
                                            *dst = true;
                                        }
                                    }
                                }
                            }
                            Err(alfars_data::DataError::ResourceLimit { .. })
                                if panel_has_any_primary => {}
                            Err(alfars_data::DataError::ResourceLimit { detail }) => {
                                return Err(LabError::ResourceLimit { detail });
                            }
                            Err(err) => {
                                return Err(LabError::Internal(format!(
                                    "primary-presence anchor panel failed: {err}"
                                )));
                            }
                        }
                    }
                }
            }
            Err(LabError::ResourceLimit { .. }) if panel_has_any_primary => {}
            Err(err) => return Err(err),
        }
    }

    Ok(Some(present))
}

/// Mask any finite values emitted on absent/unlisted cells (`!primary_present[idx]`)
/// back to `NaN` + `MissingReason::Missing` (preserving `NotInUniverse`/`NotTradable`),
/// rebuilding `FactorValue` only when at least one cell actually changes (`AF-142`).
pub(super) fn mask_factor_value_by_primary_presence(
    value: &alfars_expr::FactorValue,
    primary_present: &[bool],
) -> Result<Option<alfars_expr::FactorValue>, LabError> {
    let src_vals = value.values();
    let src_miss = value.missing();
    if src_vals.len() != primary_present.len() || src_miss.len() != primary_present.len() {
        return Ok(None);
    }
    let needs_mask = primary_present
        .iter()
        .enumerate()
        .any(|(i, &p)| !p && (src_vals[i].is_finite() || src_miss[i].is_none()));
    if !needs_mask {
        return Ok(None);
    }
    let mut new_vals = src_vals.to_vec();
    let mut new_miss = src_miss.to_vec();
    for (i, &p) in primary_present.iter().enumerate() {
        if !p {
            new_vals[i] = f64::NAN;
            if new_miss[i].is_none() {
                new_miss[i] = Some(alfars_contracts::market::missing::MissingReason::Missing);
            }
        }
    }
    let masked_core = alfars_data::PanelCore::try_new(
        1,
        value.dates().to_vec(),
        value.instruments().to_vec(),
        new_vals,
        new_miss,
    )
    .map_err(|error| {
        LabError::Internal(format!(
            "factor matrix primary-presence mask PanelCore failed: {error:?}"
        ))
    })?;
    let masked = value
        .with_panel(masked_core, value.marks.clone())
        .map_err(|error| {
            LabError::Internal(format!(
                "factor matrix primary-presence mask FactorValue failed: {error:?}"
            ))
        })?;
    Ok(Some(masked))
}

struct InlineUniverseNode {
    label: String,
    expr: String,
    checked: CheckedExpr,
    parent: Option<usize>,
}

struct InlineUniverseWave {
    nodes: Vec<InlineUniverseNode>,
    targets: Vec<(String, usize)>,
}

pub(super) struct InlineUniversePlan {
    pub(super) physical_union_fields: Vec<FieldName>,
    waves: Vec<InlineUniverseWave>,
    physical_deps_by_channel: std::collections::HashMap<String, Vec<FieldName>>,
}

impl InlineUniversePlan {
    pub(super) fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }

    pub(super) fn expand_fields(&self, fields: &[FieldName]) -> Vec<FieldName> {
        if self.physical_deps_by_channel.is_empty() {
            return fields.to_vec();
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for f in fields {
            let bare = union_field_name(f);
            if let Some(deps) = self.physical_deps_by_channel.get(&bare) {
                for dep in deps {
                    let key = union_field_name(dep);
                    if seen.insert(key) {
                        out.push(dep.clone());
                    }
                }
            } else if seen.insert(bare) {
                out.push(f.clone());
            }
        }
        out.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        out.dedup_by(|a, b| a.as_str() == b.as_str());
        out
    }
}

fn dataset_physical_field_names(lab: &AlfarsLab, frequency: Frequency) -> BTreeSet<String> {
    let Some(env) = lab.data_env() else {
        return BTreeSet::new();
    };
    let route_key = catalog_frequency_label(frequency);
    env.env
        .routes
        .get(route_key)
        .and_then(|ds_name| env.env.registry.resolve(ds_name).ok())
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .map(|meta| {
            meta.contract
                .fields
                .iter()
                .map(|f| f.name.as_str().to_string())
                .collect()
        })
        .unwrap_or_default()
}

fn classify_inline_universe(
    lab: &AlfarsLab,
    bare: &str,
    physical_catalog: &BTreeSet<String>,
) -> Result<Option<String>, LabError> {
    if bare == "symbol" || bare.ends_with("_asof") {
        return Ok(None);
    }
    if let Some(uname) = bare.strip_prefix(INLINE_UNIV_PREFIX) {
        if lab.field_universe_chain(uname).is_some() {
            return Ok(Some(uname.to_string()));
        }
        return Err(LabError::Universe {
            detail: format!("unknown universe {uname:?} referenced in in_universe(...)"),
        });
    }
    if !physical_catalog.contains(bare) && lab.field_universe_chain(bare).is_some() {
        return Ok(Some(bare.to_string()));
    }
    Ok(None)
}

/// Inspect `requested_fields` for references to registered `UniverseSpec` names
/// (either bare `U_hold` when not shadowed by a physical column, or explicit
/// `in_universe('U_hold')`), expand their cascading parent chains into
/// topologically ordered evaluation waves, and return the real physical fields
/// to load from the data pool (AF-049).
pub(super) fn build_inline_universe_plan(
    lab: &AlfarsLab,
    requested_fields: &[FieldName],
    frequency: Frequency,
    operators: &OperatorRegistry,
) -> Result<InlineUniversePlan, LabError> {
    let physical_catalog = dataset_physical_field_names(lab, frequency);

    struct TargetInfo {
        channel_name: String,
        chain_steps: Vec<(String, String, CheckedExpr)>,
        inline_deps: BTreeSet<String>,
        direct_physical: Vec<FieldName>,
    }

    let mut targets: std::collections::BTreeMap<String, TargetInfo> =
        std::collections::BTreeMap::new();
    let mut pending: std::collections::VecDeque<(String, String)> =
        std::collections::VecDeque::new();
    let mut base_physical: Vec<FieldName> = Vec::new();
    let mut base_physical_seen: BTreeSet<String> = BTreeSet::new();

    for f in requested_fields {
        let bare = union_field_name(f);
        if let Some(uname) = classify_inline_universe(lab, &bare, &physical_catalog)? {
            if !targets.contains_key(&bare) {
                pending.push_back((bare, uname));
            }
        } else if base_physical_seen.insert(bare) {
            base_physical.push(f.clone());
        }
    }

    if pending.is_empty() {
        return Ok(InlineUniversePlan {
            physical_union_fields: requested_fields.to_vec(),
            waves: Vec::new(),
            physical_deps_by_channel: std::collections::HashMap::new(),
        });
    }

    while let Some((channel_name, uname)) = pending.pop_front() {
        if targets.contains_key(&channel_name) {
            continue;
        }
        let chain = lab
            .field_universe_chain(&uname)
            .ok_or_else(|| LabError::Universe {
                detail: format!("unknown universe {uname:?}"),
            })?;
        let mut chain_steps: Vec<(String, String, CheckedExpr)> = Vec::with_capacity(chain.len());
        let mut inline_deps: BTreeSet<String> = BTreeSet::new();
        let mut direct_physical: Vec<FieldName> = Vec::new();
        let mut phys_seen: BTreeSet<String> = BTreeSet::new();

        for def in chain {
            let parsed = parse_checked_program(&def.expr, operators).map_err(|error| {
                LabError::Universe {
                    detail: format!(
                        "universe {:?} mask expression {:?} parse failed: {error:?}",
                        def.name, def.expr
                    ),
                }
            })?;
            for rf in parsed.referenced_fields() {
                let dep_bare = union_field_name(rf);
                if let Some(dep_uname) =
                    classify_inline_universe(lab, &dep_bare, &physical_catalog)?
                {
                    if dep_bare == channel_name {
                        return Err(LabError::Universe {
                            detail: format!(
                                "cyclic inline universe reference in {uname:?} (self-reference {dep_bare:?})"
                            ),
                        });
                    }
                    inline_deps.insert(dep_bare.clone());
                    if !targets.contains_key(&dep_bare) {
                        pending.push_back((dep_bare, dep_uname));
                    }
                } else if phys_seen.insert(dep_bare) {
                    direct_physical.push(rf.clone());
                }
            }
            chain_steps.push((def.name, def.expr, parsed));
        }

        targets.insert(
            channel_name.clone(),
            TargetInfo {
                channel_name,
                chain_steps,
                inline_deps,
                direct_physical,
            },
        );
    }

    let mut resolved: BTreeSet<String> = BTreeSet::new();
    let mut waves: Vec<InlineUniverseWave> = Vec::new();
    let mut physical_deps_by_channel: std::collections::HashMap<String, Vec<FieldName>> =
        std::collections::HashMap::new();

    while resolved.len() < targets.len() {
        let ready_keys: Vec<String> = targets
            .iter()
            .filter(|(k, info)| {
                !resolved.contains(*k) && info.inline_deps.iter().all(|d| resolved.contains(d))
            })
            .map(|(k, _)| k.clone())
            .collect();
        if ready_keys.is_empty() {
            let stuck: Vec<&str> = targets
                .keys()
                .filter(|k| !resolved.contains(*k))
                .map(String::as_str)
                .collect();
            return Err(LabError::Universe {
                detail: format!("cyclic inline universe reference among: {stuck:?}"),
            });
        }

        let mut nodes: Vec<InlineUniverseNode> = Vec::new();
        let mut node_index: std::collections::HashMap<(Option<usize>, String, String), usize> =
            std::collections::HashMap::new();
        let mut wave_targets: Vec<(String, usize)> = Vec::with_capacity(ready_keys.len());

        for key in &ready_keys {
            let Some(info) = targets.get(key) else {
                continue;
            };
            let mut parent_idx: Option<usize> = None;
            for (label, expr_src, checked) in &info.chain_steps {
                let nkey = (parent_idx, label.clone(), expr_src.clone());
                let cur_idx = if let Some(&existing) = node_index.get(&nkey) {
                    existing
                } else {
                    let idx = nodes.len();
                    nodes.push(InlineUniverseNode {
                        label: label.clone(),
                        expr: expr_src.clone(),
                        checked: checked.clone(),
                        parent: parent_idx,
                    });
                    node_index.insert(nkey, idx);
                    idx
                };
                parent_idx = Some(cur_idx);
            }
            if let Some(final_idx) = parent_idx {
                wave_targets.push((info.channel_name.clone(), final_idx));
            }

            let mut full_phys: Vec<FieldName> = Vec::new();
            let mut full_seen: BTreeSet<String> = BTreeSet::new();
            for pf in &info.direct_physical {
                if full_seen.insert(union_field_name(pf)) {
                    full_phys.push(pf.clone());
                }
            }
            for dep in &info.inline_deps {
                if let Some(dep_phys) = physical_deps_by_channel.get(dep) {
                    for pf in dep_phys {
                        if full_seen.insert(union_field_name(pf)) {
                            full_phys.push(pf.clone());
                        }
                    }
                }
            }
            full_phys.sort_by(|a, b| a.as_str().cmp(b.as_str()));
            physical_deps_by_channel.insert(info.channel_name.clone(), full_phys);
        }

        for key in ready_keys {
            resolved.insert(key);
        }
        waves.push(InlineUniverseWave {
            nodes,
            targets: wave_targets,
        });
    }

    for deps in physical_deps_by_channel.values() {
        for pf in deps {
            if base_physical_seen.insert(union_field_name(pf)) {
                base_physical.push(pf.clone());
            }
        }
    }
    base_physical.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    base_physical.dedup_by(|a, b| a.as_str() == b.as_str());

    Ok(InlineUniversePlan {
        physical_union_fields: base_physical,
        waves,
        physical_deps_by_channel,
    })
}

/// Evaluate any inline registered `UniverseSpec` channels planned by
/// `build_inline_universe_plan` in topological wave order and inject their
/// causal `1.0 / 0.0` channels directly into the shared `Panel` with zero panel
/// clones.
#[allow(
    clippy::too_many_arguments,
    reason = "inline dynamic universe injection and mask evaluation thread panel, operators, engine, and participation state"
)]
pub(super) fn inject_inline_universe_channels(
    panel: Panel,
    plan: &InlineUniversePlan,
    market: &str,
    operators: &OperatorRegistry,
    engine: &EvalEngine,
    base_participation: Option<&Participation>,
    calendar_days: Option<&Arc<[i32]>>,
) -> Result<Arc<[ExprInput]>, LabError> {
    let n_dates = panel.dates().len();
    let n_instr = panel.instruments().len();
    let total_cells = n_dates * n_instr;

    // AF-100: Record primary bar presence per `(date, instrument)` cell across all loaded
    // physical channels BEFORE injecting derived inline-universe channels so `in_universe(...)`
    // emits `NaN` on not-yet-listed / delisted cells rather than finite `0.0`.
    let present: Vec<bool> = if plan.is_empty() {
        Vec::new()
    } else {
        let mut p = vec![false; total_cells];
        for ch_idx in 0..panel.fields().len() {
            if let Ok(vals) = panel.core.channel_values(ch_idx) {
                for (dst, &v) in p.iter_mut().zip(vals.iter()) {
                    if v.is_finite() {
                        *dst = true;
                    }
                }
            }
        }
        p
    };

    let base_bits: Option<(Arc<Vec<u8>>, usize, String)> = if plan.is_empty() {
        None
    } else {
        base_participation.map(|bp| {
            let mut bits = vec![0u8; total_cells];
            if n_instr > 0 {
                for (row_set, row_bits) in bp.members.iter().zip(bits.chunks_exact_mut(n_instr)) {
                    for (inst, bit) in panel.instruments().iter().zip(row_bits.iter_mut()) {
                        if row_set.contains(inst) {
                            *bit = 1;
                        }
                    }
                }
            }
            (Arc::new(bits), bp.min_count, bp.fingerprint.clone())
        })
    };

    let mut shared: Arc<[ExprInput]> = Arc::from(vec![ExprInput::panel(panel)]);
    if plan.is_empty() {
        return Ok(shared);
    }

    for wave in &plan.waves {
        let mut node_bits: Vec<(Arc<Vec<u8>>, usize, String)> =
            Vec::with_capacity(wave.nodes.len());
        for node in &wave.nodes {
            let parent_dense: Option<(Arc<Vec<u8>>, usize, String)> = match node.parent {
                Some(p_idx) => Some(
                    node_bits
                        .get(p_idx)
                        .ok_or_else(|| {
                            LabError::Internal(format!(
                                "inline universe parent node index {p_idx} out of bounds"
                            ))
                        })?
                        .clone(),
                ),
                None => base_bits.clone(),
            };
            let prepared = PreparedEvalRequest::new_shared_with_dense_mask(
                FactorId::unassigned(),
                node.checked.clone(),
                Arc::clone(&shared),
                market.to_string(),
                None,
                parent_dense.clone(),
                operators,
            )
            .map_err(|error| {
                LabError::Internal(format!(
                    "inline universe {:?} prepare failed: {error:?}",
                    node.label
                ))
            })?
            .with_calendar_days(calendar_days.cloned());
            let mask_vals = engine.evaluate_raw_matrix(&prepared).map_err(|error| {
                LabError::Internal(format!(
                    "inline universe {:?} evaluate failed: {error:?}",
                    node.label
                ))
            })?;

            let mut cur_bits = vec![0u8; total_cells];
            if let Some((ref pb, _, _)) = parent_dense {
                for ((&p, &v), dst) in pb.iter().zip(mask_vals.iter()).zip(cur_bits.iter_mut()) {
                    if p != 0 && v.is_finite() && v != 0.0 {
                        *dst = 1;
                    }
                }
            } else {
                for (&v, dst) in mask_vals.iter().zip(cur_bits.iter_mut()) {
                    if v.is_finite() && v != 0.0 {
                        *dst = 1;
                    }
                }
            }

            let min_cnt = parent_dense.as_ref().map_or(0, |(_, mc, _)| *mc);
            let fp = format!("inline-univ:{}:{}", node.label, node.expr.len());
            node_bits.push((Arc::new(cur_bits), min_cnt, fp));
        }

        let mut wave_channels: Vec<(FieldName, Vec<f64>)> = Vec::with_capacity(wave.targets.len());
        for (channel_name, final_idx) in &wave.targets {
            let bits = &node_bits
                .get(*final_idx)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "inline universe target node index {final_idx} out of bounds"
                    ))
                })?
                .0;
            let mut mat = vec![f64::NAN; total_cells];
            for ((dst, &b), &has_bar) in mat.iter_mut().zip(bits.iter()).zip(present.iter()) {
                if b != 0 {
                    *dst = 1.0;
                } else if has_bar {
                    *dst = 0.0;
                }
            }
            wave_channels.push((FieldName::new(channel_name), mat));
        }

        let slice_mut = Arc::get_mut(&mut shared).ok_or_else(|| {
            LabError::Internal("inline universe injection panel still borrowed".into())
        })?;
        let Some(ExprInput::Panel(panel_box)) = slice_mut.first_mut() else {
            return Err(LabError::Internal(
                "inline universe input carrier is not a Panel".into(),
            ));
        };
        panel_box
            .insert_derived_channels(wave_channels)
            .map_err(|error| {
                LabError::Internal(format!("inline universe channel insert failed: {error:?}"))
            })?;
    }

    Ok(shared)
}

/// Resolve a dynamic universe (flat or cascading `UniverseSpec` chain) and/or
/// explicit `mask` expression into `(lake_universe, ordered_mask_steps)`.
///
/// Each `(label, expr)` step is evaluated in root-to-child order with the
/// preceding step's `Participation` passed into `EvalEngine` so `cs_*` operators
/// inside a child `UniverseSpec` compute strictly over its `parent` cross-section
/// while `ts_*` operators still run on full continuous instrument history.
pub(crate) fn resolve_effective_universe_and_mask_chain<'a>(
    lab: &AlfarsLab,
    universe: Option<&'a str>,
    mask: Option<&'a str>,
) -> (Option<&'a str>, Vec<(String, String)>) {
    let mut lake_universe = universe;
    let mut steps: Vec<(String, String)> = Vec::new();
    let mut push_unique = |label: String, expr: String| {
        if steps.last().is_none_or(|(l, e)| l != &label || e != &expr) {
            steps.push((label, expr));
        }
    };
    if let Some(u) = universe
        && let Some(chain) = lab.field_universe_chain(u)
    {
        lake_universe = None;
        for def in chain {
            push_unique(def.name, def.expr);
        }
    }
    if let Some(m) = mask
        && !m.trim().is_empty()
    {
        let mt = m.trim();
        if let Some(chain) = lab.field_universe_chain(mt) {
            for def in chain {
                push_unique(def.name, def.expr);
            }
        } else {
            push_unique(mt.to_string(), mt.to_string());
        }
    }
    (lake_universe, steps)
}

/// Build a `Participation` from a flat `(n_dates * n_instr)` active byte mask in parallel.
fn participation_from_dense_mask(
    dates: &[alfars_core::time::TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    active_bits: &[u8],
    label: &str,
    mask_expr: &str,
    prev: Option<&Participation>,
) -> Participation {
    use crate::Sha256Hasher;
    use rayon::prelude::*;

    let n_dates = dates.len();
    let n_instr = instruments.len();
    let members: Vec<BTreeSet<alfars_core::ids::InstrumentId>> =
        if n_dates >= 16 && n_dates * n_instr >= 50_000 {
            (0..n_dates)
                .into_par_iter()
                .map(|r| {
                    let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
                    instruments
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &inst)| (row_bits[c] != 0).then_some(inst))
                        .collect()
                })
                .collect()
        } else {
            (0..n_dates)
                .map(|r| {
                    let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
                    instruments
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &inst)| (row_bits[c] != 0).then_some(inst))
                        .collect()
                })
                .collect()
        };

    let mut hasher = Sha256Hasher::new();
    hasher.update(b"alfars.dynamic-mask.v2\0");
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    hasher.update(mask_expr.as_bytes());
    hasher.update(b"\0");
    if let Some(p) = prev {
        hasher.update(p.fingerprint.as_bytes());
        hasher.update(b"\0");
    }
    for r in 0..n_dates {
        let day_u32 = alfars_core::time::Date::try_from(dates[r])
            .map_or(u32::MAX, alfars_core::time::Date::days);
        hasher.update(day_u32.to_le_bytes());
        let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
        for (c, &inst) in instruments.iter().enumerate() {
            if row_bits[c] != 0 {
                hasher.update(inst.as_u64().to_le_bytes());
            }
        }
    }
    let fingerprint: String = hasher.finalize_hex();
    Participation {
        members,
        min_count: prev.map_or(0, |p| p.min_count),
        fingerprint,
    }
}

/// Evaluate an ordered chain of dynamic PIT boolean/numeric mask expressions on
/// the full continuous `Panel`, passing each parent's `Participation` into the
/// next step so child `cs_*` operators compute strictly over active parent
/// members while `ts_*` keeps continuous history (AF-034).
#[allow(
    clippy::too_many_arguments,
    reason = "inline dynamic universe injection and mask evaluation thread panel, operators, engine, and participation state"
)]
pub(crate) fn build_dynamic_participation_chain(
    shared: &Arc<[ExprInput]>,
    steps: &[(String, String, CheckedExpr)],
    market: &str,
    operators: &OperatorRegistry,
    engine: &EvalEngine,
    mut acc: Option<Participation>,
    calendar_days: Option<&Arc<[i32]>>,
) -> Result<Participation, LabError> {
    let mut prev_bits: Option<Vec<u8>> = None;

    for (label, mask_expr, mask_prog) in steps {
        let prepared = PreparedEvalRequest::new_shared(
            FactorId::unassigned(),
            mask_prog.clone(),
            Arc::clone(shared),
            market.to_string(),
            None,
            acc.clone(),
            operators,
        )
        .map_err(|error| LabError::Internal(format!("dynamic mask prepare failed: {error:?}")))?
        .with_calendar_days(calendar_days.cloned());
        let val = engine.evaluate_batch(&prepared).map_err(|error| {
            LabError::Internal(format!("dynamic mask evaluate failed: {error:?}"))
        })?;
        let core = val.panel();
        let dates = core.dates();
        let instruments = core.instruments();
        let n_dates = dates.len();
        let n_instr = instruments.len();
        let mask_vals = core
            .channel_values(0)
            .map_err(|error| LabError::Internal(format!("dynamic mask channel: {error:?}")))?;

        let mut active_bits = vec![0u8; n_dates * n_instr];
        if let Some(ref pb) = prev_bits {
            for idx in 0..(n_dates * n_instr) {
                let v = mask_vals[idx];
                if pb[idx] != 0 && v.is_finite() && v != 0.0 {
                    active_bits[idx] = 1;
                }
            }
        } else if let Some(ref prev_p) = acc {
            for (r, prev_row) in prev_p.members.iter().enumerate().take(n_dates) {
                let off = r * n_instr;
                for (c, inst) in instruments.iter().enumerate() {
                    let v = mask_vals[off + c];
                    if v.is_finite() && v != 0.0 && prev_row.contains(inst) {
                        active_bits[off + c] = 1;
                    }
                }
            }
        } else {
            for idx in 0..(n_dates * n_instr) {
                let v = mask_vals[idx];
                if v.is_finite() && v != 0.0 {
                    active_bits[idx] = 1;
                }
            }
        }

        acc = Some(participation_from_dense_mask(
            dates,
            instruments,
            &active_bits,
            label,
            mask_expr,
            acc.as_ref(),
        ));
        prev_bits = Some(active_bits);
    }
    acc.ok_or_else(|| LabError::Internal("empty dynamic participation chain".into()))
}

/// Evaluate one or more cascading `UniverseSpec`s (or mask expressions) in a
/// single shared Panel assembly pass, deduplicating shared parent steps in
/// topological order and avoiding `BTreeSet` construction for leaf universes.
pub fn eval_universe_masks_matrix(
    lab: &mut AlfarsLab,
    mask_or_names: &[String],
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixManyOutput, LabError> {
    if lab.data_env().is_none_or(|env| env.has_onboarding_inputs()) {
        return Err(LabError::Internal(
            "universe evaluation requires a configured data environment".into(),
        ));
    }
    if mask_or_names.is_empty() {
        return Ok(RawFactorMatrixManyOutput {
            dates: Vec::new(),
            codes: Vec::new(),
            values: Vec::new(),
            failures: Vec::new(),
        });
    }

    let operators = OperatorRegistry::platform();
    // Deduplicated topological node list across all requested universe chains.
    // Each node is uniquely identified by `(parent_node_idx, label, expr)`.
    struct MaskNode {
        label: String,
        expr: String,
        checked: CheckedExpr,
        parent: Option<usize>,
        has_children: bool,
    }
    let mut nodes: Vec<MaskNode> = Vec::new();
    let mut node_index: std::collections::HashMap<(Option<usize>, String, String), usize> =
        std::collections::HashMap::new();
    let mut target_node_by_name: Vec<(String, usize)> = Vec::with_capacity(mask_or_names.len());
    let mut union_fields: Vec<alfars_data::FieldName> = Vec::new();
    let mut union_seen: BTreeSet<String> = BTreeSet::new();
    let mut lake_universe: Option<&str> = None;

    for req_name in mask_or_names {
        let (lu, step_specs) =
            resolve_effective_universe_and_mask_chain(lab, None, Some(req_name.as_str()));
        if step_specs.is_empty() {
            return Err(LabError::Universe {
                detail: format!("universe or mask {req_name:?} is empty"),
            });
        }
        if lake_universe.is_none() {
            lake_universe = lu;
        }
        let mut parent_idx: Option<usize> = None;
        for (label, expr_src) in step_specs {
            let key = (parent_idx, label.clone(), expr_src.clone());
            let cur_idx = if let Some(&existing) = node_index.get(&key) {
                existing
            } else {
                let parsed = parse_checked_program(&expr_src, &operators).map_err(|error| {
                    LabError::Universe {
                        detail: format!(
                            "universe mask expression {expr_src:?} parse failed: {error:?}"
                        ),
                    }
                })?;
                for f in parsed.referenced_fields() {
                    let fkey = union_field_name(f);
                    if union_seen.insert(fkey) {
                        union_fields.push(f.clone());
                    }
                }
                let idx = nodes.len();
                if let Some(p_idx) = parent_idx {
                    nodes[p_idx].has_children = true;
                }
                nodes.push(MaskNode {
                    label,
                    expr: expr_src,
                    checked: parsed,
                    parent: parent_idx,
                    has_children: false,
                });
                node_index.insert(key, idx);
                idx
            };
            parent_idx = Some(cur_idx);
        }
        let target_idx = parent_idx.ok_or_else(|| {
            LabError::Internal(format!("universe mask chain empty for {req_name:?}"))
        })?;
        target_node_by_name.push((req_name.clone(), target_idx));
    }

    union_fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    let inline_plan = build_inline_universe_plan(lab, &union_fields, Frequency::D1, &operators)?;
    let physical_fields = if inline_plan.is_empty() {
        union_fields
    } else {
        inline_plan.physical_union_fields.clone()
    };
    let refs =
        lab.factor_run_data_refs_for_fields(&physical_fields, Frequency::D1, lake_universe)?;
    let research_ctx = lab
        .research_ctx()
        .ok_or_else(|| LabError::Internal("universe evaluation requires set_cutoff(...)".into()))?;
    let resolved = {
        let (env_mut, audit_mut) = lab
            .data_env_and_audit_mut("universe evaluation requires a configured data environment")?;
        resolve_factor_panel_inputs_key(
            env_mut,
            &refs,
            &physical_fields,
            Frequency::D1,
            audit_mut,
            "eval_universe_masks",
            research_ctx,
            Some(max_task_allocation_bytes),
            true,
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env_mut().ok_or_else(|| {
            LabError::Internal("universe evaluation requires a configured data environment".into())
        })?;
        assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            "CN",
            Frequency::D1,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let FactorPanelAssembly {
        panel,
        participation: base_participation,
        ..
    } = assembly;
    let dates = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let codes = resolve_symbols(lab, &instruments)?;
    let n_dates = dates.len();
    let n_instr = instruments.len();
    let total_cells = n_dates * n_instr;

    let base_bits: Option<(Arc<Vec<u8>>, usize, String)> = base_participation.as_ref().map(|bp| {
        let mut bits = vec![0u8; total_cells];
        for (r, row_set) in bp.members.iter().enumerate().take(n_dates) {
            let off = r * n_instr;
            for (c, inst) in instruments.iter().enumerate() {
                if row_set.contains(inst) {
                    bits[off + c] = 1;
                }
            }
        }
        (Arc::new(bits), bp.min_count, bp.fingerprint.clone())
    });

    let calendar_days = lab.full_trading_calendar_days();
    let engine = EvalEngine::new(&operators);
    let shared = inject_inline_universe_channels(
        panel,
        &inline_plan,
        "CN",
        &operators,
        &engine,
        base_participation.as_ref(),
        calendar_days.as_ref(),
    )?;

    let mut node_bits: Vec<(Arc<Vec<u8>>, usize, String)> = Vec::with_capacity(nodes.len());

    for node in &nodes {
        let parent_dense: Option<(Arc<Vec<u8>>, usize, String)> = match node.parent {
            Some(p_idx) => Some(node_bits[p_idx].clone()),
            None => base_bits.clone(),
        };
        let prepared = PreparedEvalRequest::new_shared_with_dense_mask(
            FactorId::unassigned(),
            node.checked.clone(),
            Arc::clone(&shared),
            "CN".to_string(),
            None,
            parent_dense.clone(),
            &operators,
        )
        .map_err(|error| LabError::Internal(format!("dynamic mask prepare failed: {error:?}")))?
        .with_calendar_days(calendar_days.clone());
        let mask_vals = engine.evaluate_raw_matrix(&prepared).map_err(|error| {
            LabError::Internal(format!("dynamic mask evaluate failed: {error:?}"))
        })?;

        let mut cur_bits = vec![0u8; total_cells];
        if let Some((ref pb, _, _)) = parent_dense {
            for idx in 0..total_cells {
                let v = mask_vals[idx];
                if pb[idx] != 0 && v.is_finite() && v != 0.0 {
                    cur_bits[idx] = 1;
                }
            }
        } else {
            for idx in 0..total_cells {
                let v = mask_vals[idx];
                if v.is_finite() && v != 0.0 {
                    cur_bits[idx] = 1;
                }
            }
        }

        let min_cnt = parent_dense.as_ref().map_or(0, |(_, mc, _)| *mc);
        let fp = format!("dense:{}:{}", node.label, node.expr.len());
        let _ = node.has_children;
        node_bits.push((Arc::new(cur_bits), min_cnt, fp));
    }

    let mut values: Vec<(String, Vec<f64>)> = Vec::with_capacity(target_node_by_name.len());
    for (req_name, n_idx) in target_node_by_name {
        let bits = &node_bits[n_idx].0;
        let mut mat = vec![0.0_f64; total_cells];
        for (dst, &b) in mat.iter_mut().zip(bits.iter()) {
            if b != 0 {
                *dst = 1.0;
            }
        }
        values.push((req_name, mat));
    }

    Ok(RawFactorMatrixManyOutput {
        dates,
        codes,
        values,
        failures: Vec::new(),
    })
}

/// Evaluate a registered cascading `UniverseSpec` (or ad-hoc mask expression)
/// into a `(dates x instruments)` `1.0 / 0.0` matrix using parent-scoped Rust
/// `EvalEngine` participation.
pub fn eval_universe_mask_matrix(
    lab: &mut AlfarsLab,
    mask_or_name: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixOutput, LabError> {
    let mut batch = eval_universe_masks_matrix(
        lab,
        &[mask_or_name.to_string()],
        max_task_allocation_bytes,
        max_threads,
    )?;
    let (_, values) = batch
        .values
        .pop()
        .ok_or_else(|| LabError::Internal("eval_universe_mask_matrix empty result".into()))?;
    let instruments: Vec<alfars_core::ids::InstrumentId> = batch
        .codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();
    Ok(RawFactorMatrixOutput {
        dates: batch.dates,
        instruments,
        codes: batch.codes,
        values,
        expression: mask_or_name.to_string(),
        direction: "long".to_string(),
    })
}

/// Compute daily active member count summary for a registered `UniverseSpec` or mask.
pub fn compute_universe_stats(
    lab: &mut AlfarsLab,
    name: &str,
    window: Option<(alfars_core::time::Date, alfars_core::time::Date)>,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<UniverseStatsOutput, LabError> {
    let raw = eval_universe_mask_matrix(lab, name, max_task_allocation_bytes, max_threads)?;
    let n_symbols = raw.codes.len();
    let mut dates_out = Vec::new();
    let mut daily_counts = Vec::new();
    for (r, &td) in raw.dates.iter().enumerate() {
        if let Some((w_start, w_end)) = window
            && (td < alfars_core::time::TradingDate::from(w_start)
                || td > alfars_core::time::TradingDate::from(w_end))
        {
            continue;
        }
        let off = r * n_symbols;
        let cnt = (0..n_symbols)
            .filter(|&c| {
                let v = raw.values[off + c];
                v.is_finite() && v != 0.0
            })
            .count();
        let d = alfars_core::time::Date::try_from(td)
            .map_err(|e| LabError::Internal(format!("universe stats invalid date: {e}")))?;
        let naive = chrono::NaiveDate::try_from(d)
            .map_err(|e| LabError::Internal(format!("universe stats invalid civil date: {e}")))?;
        dates_out.push(naive.format("%Y-%m-%d").to_string());
        daily_counts.push(cnt);
    }
    let n_dates = daily_counts.len();
    let (min_members, median_members, mean_members, max_members, coverage_ratio, zero_member_dates) =
        if n_dates == 0 {
            (0, 0.0, 0.0, 0, 0.0, 0)
        } else {
            let mut sorted = daily_counts.clone();
            sorted.sort_unstable();
            let min_m = sorted[0];
            let max_m = sorted[n_dates - 1];
            let med_m = if n_dates % 2 == 1 {
                sorted[n_dates / 2] as f64
            } else {
                0.5 * (sorted[n_dates / 2 - 1] + sorted[n_dates / 2]) as f64
            };
            let total: usize = daily_counts.iter().sum();
            let mean_m = total as f64 / n_dates as f64;
            let cov = if n_symbols > 0 {
                mean_m / n_symbols as f64
            } else {
                0.0
            };
            let zeros = daily_counts.iter().filter(|&&c| c == 0).count();
            (min_m, med_m, mean_m, max_m, cov, zeros)
        };
    Ok(UniverseStatsOutput {
        name: name.to_string(),
        n_dates,
        n_symbols,
        min_members,
        median_members,
        mean_members,
        max_members,
        coverage_ratio,
        zero_member_dates,
        dates: dates_out,
        daily_counts,
    })
}
