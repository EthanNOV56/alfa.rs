//! Registry-bound expression typechecking, descriptor closure expansion, and AST validation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use alfars_core::ids::FieldName;
use alfars_core::time::Frequency;

use crate::ast::{
    Expr, FactorKey, GroupKeyDecl, Literal, MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES,
    MAX_PROGRAM_NODES, ValueType, is_reserved_binding_name, vec_reduce_name,
};
use crate::error::{FactorError, sha256_hex};
use crate::operator::{
    ConstructionArgRole, ConstructionDomain, OperatorDescriptor, OperatorRegistry, OperatorSyntax,
};

use super::normalize::{
    contract, evaluate_parameter_literal, is_ts_rsquare_bivariate, merge_frequency, node_ptr,
    parse, resource, validate_cross_parameters, validate_field, validate_identifier,
    validate_parameter,
};
use super::types::{CheckedExpr, ExprStructuralStats, OperatorConstructionClosureEntry};

impl OperatorRegistry {
    pub fn check_expr(&self, raw: Expr) -> Result<CheckedExpr, FactorError> {
        check_expression(raw, self)
    }
}

#[derive(Debug, Clone, Copy)]
struct NodeMeta {
    dtype: ValueType,
    frequency: Frequency,
    /// CR-201: literals and all-neutral subtrees do not decide a grid.
    neutral: bool,
}

fn collect_let_names(root: &Expr) -> HashSet<&str> {
    let mut names = HashSet::new();
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node_ptr(node)) {
            continue;
        }
        if let Expr::Let { name, .. } = node {
            names.insert(name.as_str());
        }
        for index in (0..node.child_count()).rev() {
            if let Some(child) = node.child_at(index) {
                stack.push(child);
            }
        }
    }
    names
}

fn check_expression(raw: Expr, registry: &OperatorRegistry) -> Result<CheckedExpr, FactorError> {
    enum Frame<'a> {
        Enter(&'a Expr, usize),
        Exit(&'a Expr),
        Activate(usize),
        Deactivate(usize),
        ActivateBindingName(&'a str),
        DeactivateBindingName(&'a str),
    }

    let let_names = collect_let_names(&raw);
    let mut frames = vec![Frame::Enter(&raw, 1)];
    let mut active_path = HashSet::new();
    let mut completed = HashSet::new();
    let mut active_binding_counts = HashMap::<usize, usize>::new();
    let mut active_binding_names = HashMap::<&str, usize>::new();
    let mut subtree_field_basenames = HashMap::<usize, BTreeSet<&str>>::new();
    let mut metadata = HashMap::<usize, NodeMeta>::new();
    let mut stats = ExprStructuralStats {
        unique_nodes: 0,
        child_edges: 0,
        maximum_depth: 0,
    };
    let mut referenced_fields = HashMap::<String, FieldName>::new();
    let mut descriptors = HashMap::<String, OperatorConstructionClosureEntry>::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Activate(pointer) => {
                *active_binding_counts.entry(pointer).or_insert(0) += 1;
            }
            Frame::Deactivate(pointer) => {
                let count = active_binding_counts
                    .get_mut(&pointer)
                    .ok_or_else(|| resource("missing active Let binding owner"))?;
                *count -= 1;
                if *count == 0 {
                    active_binding_counts.remove(&pointer);
                }
            }
            Frame::ActivateBindingName(name) => {
                *active_binding_names.entry(name).or_insert(0) += 1;
            }
            Frame::DeactivateBindingName(name) => {
                let count = active_binding_names
                    .get_mut(name)
                    .ok_or_else(|| resource("missing active Let binding name"))?;
                *count -= 1;
                if *count == 0 {
                    active_binding_names.remove(name);
                }
            }
            Frame::Enter(node, depth) => {
                match node {
                    Expr::Column(field) | Expr::VectorInput(field) => {
                        let (_, basename, _) =
                            validate_field(field, matches!(node, Expr::Column(_)))?;
                        if active_binding_names.contains_key(basename.as_str()) {
                            return Err(parse(format!(
                                "binding name '{basename}' collides with a data field"
                            )));
                        }
                    }
                    Expr::GroupBy { keys, .. } => {
                        for key in keys {
                            if let GroupKeyDecl::Field(field) = key {
                                let (_, basename, _) = validate_field(&field.0, true)?;
                                if active_binding_names.contains_key(basename.as_str()) {
                                    return Err(parse(format!(
                                        "binding name '{basename}' collides with a data field"
                                    )));
                                }
                            }
                        }
                    }
                    _ => {}
                }
                let pointer = node_ptr(node);
                if active_path.contains(&pointer) {
                    return Err(resource("expression graph contains a cycle"));
                }
                if completed.contains(&pointer) {
                    if !active_binding_counts.contains_key(&pointer) {
                        return Err(resource(
                            "shared expression allocation has no active Let owner",
                        ));
                    }
                    if let Some(basenames) = subtree_field_basenames.get(&pointer) {
                        for &basename in basenames {
                            if active_binding_names.contains_key(basename) {
                                return Err(parse(format!(
                                    "binding name '{basename}' collides with a data field"
                                )));
                            }
                        }
                    }
                    stats.maximum_depth = stats.maximum_depth.max(depth);
                    if depth > MAX_PROGRAM_DEPTH {
                        return Err(resource("expression structural depth exceeds 10000"));
                    }
                    continue;
                }
                stats.unique_nodes = stats
                    .unique_nodes
                    .checked_add(1)
                    .ok_or_else(|| resource("expression node counter overflow"))?;
                if stats.unique_nodes > MAX_PROGRAM_NODES {
                    return Err(resource("expression unique-node limit exceeds 10000"));
                }
                stats.maximum_depth = stats.maximum_depth.max(depth);
                if depth > MAX_PROGRAM_DEPTH {
                    return Err(resource("expression structural depth exceeds 10000"));
                }
                stats.child_edges = stats
                    .child_edges
                    .checked_add(node.child_count())
                    .ok_or_else(|| resource("expression edge counter overflow"))?;
                if stats.child_edges > MAX_PROGRAM_EDGES {
                    return Err(resource("expression child-edge limit exceeds 40000"));
                }
                active_path.insert(pointer);
                frames.push(Frame::Exit(node));
                if let Expr::Let {
                    name,
                    binding,
                    body,
                } = node
                {
                    let next_depth = depth
                        .checked_add(1)
                        .ok_or_else(|| resource("expression depth counter overflow"))?;
                    frames.push(Frame::DeactivateBindingName(name));
                    frames.push(Frame::Deactivate(node_ptr(binding)));
                    frames.push(Frame::Enter(body, next_depth));
                    frames.push(Frame::Activate(node_ptr(binding)));
                    frames.push(Frame::Enter(binding, next_depth));
                    frames.push(Frame::ActivateBindingName(name));
                } else {
                    let next_depth = depth
                        .checked_add(1)
                        .ok_or_else(|| resource("expression depth counter overflow"))?;
                    node.for_each_child_rev(|child| {
                        frames.push(Frame::Enter(child, next_depth));
                    });
                }
            }
            Frame::Exit(node) => {
                let meta = validate_node(
                    node,
                    registry,
                    &metadata,
                    &mut referenced_fields,
                    &mut descriptors,
                )?;
                let pointer = node_ptr(node);
                if !let_names.is_empty() {
                    let mut basenames: BTreeSet<&str> = BTreeSet::new();
                    for index in 0..node.child_count() {
                        if let Some(child) = node.child_at(index)
                            && let Some(child_basenames) =
                                subtree_field_basenames.get(&node_ptr(child))
                        {
                            basenames.extend(child_basenames.iter().copied());
                        }
                    }
                    match node {
                        Expr::Column(field) => {
                            let (_, basename) = crate::ast::split_field(field);
                            if let_names.contains(basename) {
                                basenames.insert(basename);
                            }
                        }
                        Expr::VectorInput(field) => {
                            if let_names.contains(field.as_str()) {
                                basenames.insert(field.as_str());
                            }
                        }
                        Expr::GroupBy { keys, .. } => {
                            for key in keys {
                                if let GroupKeyDecl::Field(field) = key {
                                    let (_, basename) = crate::ast::split_field(&field.0);
                                    if let_names.contains(basename) {
                                        basenames.insert(basename);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    if !basenames.is_empty() {
                        subtree_field_basenames.insert(pointer, basenames);
                    }
                }
                metadata.insert(pointer, meta);
                active_path.remove(&pointer);
                completed.insert(pointer);
            }
        }
    }

    expand_descriptor_closure(registry, &mut referenced_fields, &mut descriptors)?;

    let root = metadata
        .get(&node_ptr(&raw))
        .copied()
        .ok_or_else(|| resource("checked construction did not produce root metadata"))?;
    if root.dtype != ValueType::Scalar {
        return Err(contract(
            "top-level expression must be Scalar (scalar termination)",
        ));
    }
    let canonical = raw.canonical_for_version("expr-canonical-v2")?;
    let key = FactorKey(sha256_hex(canonical.as_bytes()));
    let mut referenced_fields = referenced_fields.into_values().collect::<Vec<_>>();
    referenced_fields.sort_by(|left, right| left.0.cmp(&right.0));
    let mut operator_construction_closure = descriptors.into_values().collect::<Vec<_>>();
    operator_construction_closure.sort_by(|left, right| left.operator.0.cmp(&right.operator.0));

    Ok(CheckedExpr {
        normalized: raw,
        canonical,
        key,
        root_type: root.dtype,
        root_frequency: root.frequency,
        structural: stats,
        referenced_fields,
        operator_construction_closure,
        string_literals: BTreeMap::new(),
    })
}

fn expand_descriptor_closure(
    registry: &OperatorRegistry,
    referenced_fields: &mut HashMap<String, FieldName>,
    descriptors: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<(), FactorError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum VisitState {
        Active,
        Complete,
    }
    enum Frame {
        Enter(String),
        Exit(String),
    }

    let mut roots = descriptors.keys().cloned().collect::<Vec<_>>();
    roots.sort();
    let mut frames = roots
        .into_iter()
        .rev()
        .map(Frame::Enter)
        .collect::<Vec<_>>();
    let mut states = HashMap::<String, VisitState>::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Exit(operator) => {
                states.insert(operator, VisitState::Complete);
            }
            Frame::Enter(operator) => {
                match states.get(&operator) {
                    Some(VisitState::Complete) => continue,
                    Some(VisitState::Active) => {
                        return Err(contract(format!(
                            "operator construction dependencies contain a cycle at '{operator}'"
                        )));
                    }
                    None => {}
                }
                let descriptor =
                    registry
                        .descriptor(&operator)
                        .ok_or_else(|| FactorError::UnknownOperator {
                            name: operator.clone(),
                        })?;
                if descriptor.contract().id.0 != operator {
                    return Err(contract(format!(
                        "operator dependency '{operator}' must use canonical id '{}'",
                        descriptor.contract().id.0
                    )));
                }
                insert_descriptor(descriptor, descriptors);
                states.insert(operator.clone(), VisitState::Active);
                frames.push(Frame::Exit(operator.clone()));

                let mut dependency_targets = HashMap::<String, String>::new();
                let mut operator_dependencies = Vec::new();
                for dependency in &descriptor.contract().dependencies {
                    if dependency.reference.trim().is_empty() {
                        return Err(contract(format!(
                            "operator '{operator}' dependency reference must be nonempty"
                        )));
                    }
                    let (target, next_operator) = match &dependency.kind {
                        crate::operator::OperatorDepKind::Field(field) => {
                            let (_, _, canonical) = validate_field(&field.0, true)?;
                            referenced_fields
                                .entry(canonical.clone())
                                .or_insert_with(|| FieldName(canonical.clone()));
                            (format!("field:{canonical}"), None)
                        }
                        crate::operator::OperatorDepKind::Operator(target) => {
                            let canonical = registry.descriptor(&target.0).ok_or_else(|| {
                                FactorError::UnknownOperator {
                                    name: target.0.clone(),
                                }
                            })?;
                            if canonical.contract().id != *target {
                                return Err(contract(format!(
                                    "operator dependency '{}' must use canonical id '{}'",
                                    target.0,
                                    canonical.contract().id.0
                                )));
                            }
                            (format!("operator:{}", target.0), Some(target.0.clone()))
                        }
                    };
                    if let Some(previous) =
                        dependency_targets.insert(target.clone(), dependency.reference.clone())
                    {
                        let kind = if previous == dependency.reference {
                            "duplicate"
                        } else {
                            "conflicting"
                        };
                        return Err(contract(format!(
                            "operator '{operator}' has {kind} dependency rows for '{target}'"
                        )));
                    }
                    if let Some(next_operator) = next_operator {
                        operator_dependencies.push(next_operator);
                    }
                }
                operator_dependencies.sort();
                for dependency in operator_dependencies.into_iter().rev() {
                    frames.push(Frame::Enter(dependency));
                }
            }
        }
    }
    Ok(())
}

fn validate_node(
    node: &Expr,
    registry: &OperatorRegistry,
    metadata: &HashMap<usize, NodeMeta>,
    referenced_fields: &mut HashMap<String, FieldName>,
    descriptors: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<NodeMeta, FactorError> {
    let child = |index: usize| -> Result<NodeMeta, FactorError> {
        let child_node = node
            .child_at(index)
            .ok_or_else(|| contract("validated node child index out of bounds"))?;
        metadata
            .get(&node_ptr(child_node))
            .copied()
            .ok_or_else(|| contract("postorder validation missing child metadata"))
    };
    let meta = match node {
        Expr::Literal(Literal::Float(value)) if !value.is_finite() => {
            return Err(FactorError::Numerical {
                detail: "non-finite literal".to_string(),
            });
        }
        Expr::Literal(_) => NodeMeta {
            dtype: ValueType::Scalar,
            frequency: Frequency::D1,
            neutral: true,
        },
        Expr::Column(field) => {
            let (frequency, _basename, canonical) = validate_field(field, true)?;
            referenced_fields
                .entry(canonical.clone())
                .or_insert_with(|| FieldName(canonical));
            NodeMeta {
                dtype: ValueType::Scalar,
                frequency,
                neutral: false,
            }
        }
        Expr::VectorInput(field) => {
            let (_, _basename, canonical) = validate_field(field, false)?;
            referenced_fields
                .entry(canonical.clone())
                .or_insert_with(|| FieldName(canonical));
            NodeMeta {
                dtype: ValueType::Vector,
                frequency: Frequency::D1,
                neutral: false,
            }
        }
        Expr::VectorReduce { expr: _, op } => {
            let operator = vec_reduce_name(*op);
            let descriptor = require_descriptor(registry, operator, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::VectorReduce)?;
            let arg0 = child(0)?;
            if arg0.dtype != ValueType::Vector {
                return Err(contract(format!(
                    "operator '{operator}' requires a Vector input, got Scalar"
                )));
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::VectorIndex { .. } => {
            let descriptor = require_descriptor(registry, "vec_index", descriptors)?;
            require_syntax(descriptor, OperatorSyntax::VectorIndex)?;
            let arg0 = child(0)?;
            if arg0.dtype != ValueType::Vector {
                return Err(contract(
                    "operator 'vec_index' requires a Vector input, got Scalar",
                ));
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::Binary { op, .. } => {
            let descriptor = require_canonical_descriptor(registry, op, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Binary)?;
            if descriptor.arguments().len() != 2 {
                return Err(contract(format!(
                    "binary operator '{op}' must have arity 2"
                )));
            }
            let lhs = child(0)?;
            let rhs = child(1)?;
            if lhs.dtype != rhs.dtype {
                return Err(contract(format!(
                    "binary operator '{op}' received mixed value types"
                )));
            }
            let (frequency, neutral) =
                merge_frequency((lhs.frequency, lhs.neutral), (rhs.frequency, rhs.neutral))?;
            NodeMeta {
                dtype: if lhs.dtype == ValueType::Vector {
                    ValueType::Vector
                } else {
                    descriptor.output().dtype
                },
                frequency,
                neutral,
            }
        }
        Expr::Unary { op, .. } => {
            let descriptor = require_canonical_descriptor(registry, op, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Unary)?;
            if descriptor.arguments().len() != 1 {
                return Err(contract(format!("unary operator '{op}' must have arity 1")));
            }
            let arg0 = child(0)?;
            NodeMeta {
                dtype: if arg0.dtype == ValueType::Vector {
                    ValueType::Vector
                } else {
                    descriptor.output().dtype
                },
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::Call { name, args } => {
            let descriptor = require_canonical_descriptor(registry, name, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Call)?;
            if name == "ts_rsquare" && is_ts_rsquare_bivariate(args) {
                for index in 0..2 {
                    let arg_meta = child(index)?;
                    if arg_meta.dtype != ValueType::Scalar {
                        return Err(contract(format!(
                            "call 'ts_rsquare' arg {} value type {:?} != schema Scalar",
                            index + 1,
                            arg_meta.dtype
                        )));
                    }
                }
                for (index, param_name) in [(2usize, "w"), (3usize, "min_samples")] {
                    if let Some(argument) = args.get(index) {
                        if evaluate_parameter_literal(argument).is_none() {
                            return Err(contract(format!(
                                "call 'ts_rsquare' parameter arg {} must be a literal",
                                index + 1
                            )));
                        }
                        validate_parameter(
                            name,
                            param_name,
                            ConstructionDomain::PositiveWindowLiteral,
                            argument,
                        )?;
                    }
                }
            } else {
                let variadic_scalar = matches!(
                    name.as_str(),
                    "cs_regresi"
                        | "cs_regresi_min"
                        | "cs_neutralize"
                        | "cs_orth"
                        | "coalesce"
                        | "in_str"
                        | "interp_curve"
                        | "cashflow_irr"
                        | "ts_multi_ols_beta"
                        | "ts_multi_ols_resid"
                        | "ts_multi_ols_rsquare"
                        | "ts_multi_wls_beta"
                        | "ts_multi_wls_resid"
                        | "ts_multi_wls_rsquare"
                        | "cs_regbetas"
                );
                let required = descriptor
                    .arguments()
                    .iter()
                    .filter(|argument| !argument.optional())
                    .count();
                if args.len() < required
                    || (!variadic_scalar && args.len() > descriptor.arguments().len())
                {
                    if name == "cs_zscore" {
                        return Err(contract(
                            "operator 'cs_zscore' expects exactly 1 argument after CR-100 optional-n removal",
                        ));
                    }
                    if name == "cs_cap_neu" {
                        return Err(contract(
                            "operator 'cs_cap_neu' expects exactly 2 arguments after CR-100 optional-n removal",
                        ));
                    }
                    return Err(contract(format!(
                        "call '{name}' arity {} outside [{required}, {}]",
                        args.len(),
                        descriptor.arguments().len()
                    )));
                }
                for (index, argument) in args.iter().enumerate() {
                    let specification = descriptor
                        .arguments()
                        .get(index)
                        .or_else(|| descriptor.arguments().last())
                        .ok_or_else(|| {
                            contract(format!("variadic call '{name}' missing argument schema"))
                        })?;
                    if specification.role() == ConstructionArgRole::Parameter {
                        if evaluate_parameter_literal(argument).is_none() {
                            return Err(contract(format!(
                                "call '{name}' parameter arg {} must be a literal",
                                index + 1
                            )));
                        }
                        validate_parameter(
                            name,
                            specification.name(),
                            specification.domain(),
                            argument,
                        )?;
                    } else {
                        let arg_meta = child(index)?;
                        if arg_meta.dtype != specification.dtype() {
                            return Err(contract(format!(
                                "call '{name}' arg {} value type {:?} != schema {:?}",
                                index + 1,
                                arg_meta.dtype,
                                specification.dtype()
                            )));
                        }
                    }
                }
                validate_cross_parameters(name, args)?;
            }
            let mut frequency = (Frequency::D1, true);
            for index in 0..args.len() {
                let arg_meta = child(index)?;
                frequency = merge_frequency(frequency, (arg_meta.frequency, arg_meta.neutral))?;
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: frequency.0,
                neutral: frequency.1,
            }
        }
        Expr::Let {
            name,
            binding: _,
            body: _,
        } => {
            validate_identifier(name).map_err(parse)?;
            if is_reserved_binding_name(name) {
                return Err(parse(format!("binding name '{name}' is reserved")));
            }
            child(1)?
        }
        Expr::Align { rule, target, .. } => {
            // CR-201: `align` is the declared Q1→D1 boundary. It may consume a
            // pure-Q1 subtree, but a mixed subtree already failed at its own
            // node; the boundary does not exempt descendants.
            let arg0 = child(0)?;
            let from = arg0.frequency;
            alfars_core::time::check_frequency(from, *target, *rule)
                .map_err(|_| FactorError::FrequencyGuardrail { from, to: *target })?;
            NodeMeta {
                dtype: arg0.dtype,
                frequency: *target,
                neutral: false,
            }
        }
        Expr::GroupBy { keys, .. } => {
            if keys.is_empty() {
                return Err(contract("group_by requires at least one key"));
            }
            let mut seen = HashSet::new();
            for key in keys {
                let encoded = match key {
                    GroupKeyDecl::Field(field) => {
                        let (_, _basename, canonical) = validate_field(&field.0, true)?;
                        referenced_fields
                            .entry(canonical.clone())
                            .or_insert_with(|| FieldName(canonical.clone()));
                        format!("field:{canonical}")
                    }
                    GroupKeyDecl::Frequency(frequency) => format!("frequency:{frequency:?}"),
                };
                if !seen.insert(encoded) {
                    return Err(contract("group_by keys must be unique"));
                }
            }
            child(0)?
        }
        Expr::Conditional { .. } => {
            let cond = child(0)?;
            let then_meta = child(1)?;
            let else_meta = child(2)?;
            if cond.dtype != ValueType::Scalar {
                return Err(contract("conditional condition must be Scalar"));
            }
            if then_meta.dtype != else_meta.dtype {
                return Err(contract("conditional branches must share a value type"));
            }
            let mut frequency = (Frequency::D1, true);
            for branch in [cond, then_meta, else_meta] {
                frequency = merge_frequency(frequency, (branch.frequency, branch.neutral))?;
            }
            NodeMeta {
                dtype: then_meta.dtype,
                frequency: frequency.0,
                neutral: frequency.1,
            }
        }
    };
    Ok(meta)
}

fn require_canonical_descriptor<'a>(
    registry: &'a OperatorRegistry,
    name: &str,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<&'a OperatorDescriptor, FactorError> {
    let descriptor = registry
        .descriptor(name)
        .ok_or_else(|| FactorError::UnknownOperator {
            name: name.to_string(),
        })?;
    if descriptor.contract().id.0 != name {
        return Err(contract(format!(
            "raw expression operator '{name}' must use canonical id '{}'",
            descriptor.contract().id.0
        )));
    }
    insert_descriptor(descriptor, closure);
    Ok(descriptor)
}

fn require_descriptor<'a>(
    registry: &'a OperatorRegistry,
    name: &str,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<&'a OperatorDescriptor, FactorError> {
    let descriptor = registry
        .descriptor(name)
        .ok_or_else(|| FactorError::UnknownOperator {
            name: name.to_string(),
        })?;
    insert_descriptor(descriptor, closure);
    Ok(descriptor)
}

fn insert_descriptor(
    descriptor: &OperatorDescriptor,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) {
    let contract = descriptor.contract();
    closure
        .entry(contract.id.0.clone())
        .or_insert_with(|| OperatorConstructionClosureEntry {
            operator: contract.id.clone(),
            operator_version: contract.version,
            construction_schema_version: descriptor.construction_schema_version(),
            construction_fingerprint: descriptor.construction_fingerprint().to_string(),
        });
}

fn require_syntax(
    descriptor: &OperatorDescriptor,
    actual: OperatorSyntax,
) -> Result<(), FactorError> {
    if descriptor.syntax() != actual {
        return Err(contract(format!(
            "operator '{}' requires {:?} syntax, not {:?}",
            descriptor.contract().id.0,
            descriptor.syntax(),
            actual
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::operator::{OperatorId, OperatorVersion};

    use super::*;
    use crate::operator::{
        AllMissing, ArgSpec, BoundarySemantics, DomainSemantics, EmptyInput, NegativeValue,
        OperatorContract, OperatorDep, OperatorDepKind, OutputSpec, RankSemantics, RankStability,
        TieRule, ValueDomain, WindowFill, ZeroDivision,
    };

    fn registry() -> OperatorRegistry {
        OperatorRegistry::platform()
    }

    fn column(name: &str) -> Arc<Expr> {
        Arc::new(Expr::Column(name.to_string()))
    }

    fn integer(value: i64) -> Arc<Expr> {
        Arc::new(Expr::Literal(Literal::Integer(value)))
    }

    fn assert_rejected(raw: Expr) {
        assert!(registry().check_expr(raw).is_err());
    }

    fn custom_contract(name: &str, dependencies: Vec<OperatorDep>) -> OperatorContract {
        OperatorContract {
            id: OperatorId::from_name_for_tests(name),
            aliases: Vec::new(),
            input_schema: vec![ArgSpec {
                name: "x".to_string(),
                dtype: ValueType::Scalar,
                is_parameter: false,
                optional: false,
            }],
            output_schema: OutputSpec {
                dtype: ValueType::Scalar,
                value_domain: ValueDomain::Numeric,
            },
            version: OperatorVersion::for_tests(1),
            dependencies,
            boundary: BoundarySemantics {
                window_fill: WindowFill::NaN,
                empty_input: EmptyInput::NaN,
                all_missing: AllMissing::NaN,
            },
            domain: DomainSemantics {
                zero_division: ZeroDivision::NaN,
                negative_value: NegativeValue::Allow,
            },
            rank_semantics: RankSemantics {
                tie_rule: TieRule::Average,
                rank_stability: RankStability::Stable,
            },
        }
    }

    #[test]
    fn expr_checked_construction_counterexamples() {
        let operators = registry();
        let checked = crate::parser::parse_checked_expression(
            "ts_mean(1d:close, 5) + abs(1d:open)",
            &operators,
        )
        .expect("valid expression checks");
        assert_eq!(checked.root_type(), ValueType::Scalar);
        assert_eq!(checked.root_frequency(), Frequency::D1);
        assert_eq!(checked.referenced_fields().len(), 2);
        assert_eq!(checked.operator_construction_closure().len(), 3);

        // An operator may exist in the language without being executable.
        // Capability rejection is deliberately later than construction and
        // earlier than input binding.
        let declared = operators
            .check_expr(Expr::Call {
                name: "event_agg".to_string(),
                args: vec![column("close"), integer(5), integer(1), integer(1)],
            })
            .expect("declared-only expressions remain language-valid");
        assert_eq!(
            declared.require_executable(&operators),
            Err(FactorError::ContractViolation {
                detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations".to_string(),
            })
        );

        // Wrong raw variants and non-canonical raw spellings never survive
        // registry-bound construction.
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "ts_mean".to_string(),
            right: integer(5),
        });
        assert_rejected(Expr::Unary {
            op: "returns".to_string(),
            expr: column("close"),
        });
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "+".to_string(),
            right: column("open"),
        });

        // A Let owner dominates only its body. Reusing the same allocation
        // in a later sibling is an out-of-scope DAG edge, even though the
        // pointed-to node is structurally a valid column.
        let shared = column("close");
        assert!(matches!(
            operators.check_expr(Expr::Binary {
                left: Arc::new(Expr::Let {
                    name: "owned".to_string(),
                    binding: Arc::clone(&shared),
                    body: Arc::clone(&shared),
                }),
                op: "add".to_string(),
                right: shared,
            }),
            Err(FactorError::ResourceLimit { ref detail })
                if detail.contains("no active Let owner")
        ));

        // Type, identifier, grouping, literal, and parameter errors are all
        // construction errors, not evaluator discoveries.
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "add".to_string(),
            right: Arc::new(Expr::VectorInput("ohlc4".to_string())),
        });
        assert_rejected(Expr::Column("2d:close".to_string()));
        assert_rejected(Expr::Let {
            name: "bad-name".to_string(),
            binding: column("close"),
            body: column("close"),
        });
        assert_rejected(Expr::GroupBy {
            expr: column("close"),
            keys: Vec::new(),
        });
        assert_rejected(Expr::Literal(Literal::Float(f64::INFINITY)));
        assert_rejected(Expr::Call {
            name: "ts_mean".to_string(),
            args: vec![column("close"), integer(0)],
        });
        assert_rejected(Expr::Call {
            name: "ts_quantile".to_string(),
            args: vec![
                column("close"),
                integer(5),
                Arc::new(Expr::Literal(Literal::Float(1.1))),
            ],
        });

        // CR-100 removes the undefined optional n forms from current
        // construction while historical codecs retain replay ownership.
        assert_rejected(Expr::Call {
            name: "cs_zscore".to_string(),
            args: vec![column("close"), integer(5)],
        });
        assert_rejected(Expr::Call {
            name: "cs_cap_neu".to_string(),
            args: vec![column("close"), column("total_mv"), integer(5)],
        });
    }

    #[test]
    fn expr_checked_let_names_follow_lexical_scope() {
        let operators = registry();
        let inner_binding = integer(2);
        let shadowed = Expr::Let {
            name: "x".to_string(),
            binding: integer(1),
            body: Arc::new(Expr::Let {
                name: "x".to_string(),
                binding: Arc::clone(&inner_binding),
                body: inner_binding,
            }),
        };
        operators
            .check_expr(shadowed)
            .expect("an inner Let may shadow an outer binding");

        let sibling = |value| {
            let binding = integer(value);
            Arc::new(Expr::Let {
                name: "local".to_string(),
                binding: Arc::clone(&binding),
                body: binding,
            })
        };
        operators
            .check_expr(Expr::Binary {
                left: sibling(1),
                op: "add".to_string(),
                right: sibling(2),
            })
            .expect("same-named bindings in disjoint branches do not share a scope");

        let colliding_field = Arc::new(Expr::Column("1d:close".to_string()));
        assert!(matches!(
            operators.check_expr(Expr::Let {
                name: "close".to_string(),
                binding: Arc::clone(&colliding_field),
                body: colliding_field,
            }),
            Err(FactorError::Parse { ref source }) if source.contains("collides with a data field")
        ));
    }

    #[test]
    fn expr_checked_construction_closure_is_transitive_and_fail_closed() {
        let field_dependency = OperatorDep {
            kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
            reference: "operator-input".to_string(),
        };
        let leaf_dependency = OperatorDep {
            kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("leaf")),
            reference: "kernel".to_string(),
        };
        let mut operators = OperatorRegistry::empty_for_tests();
        operators
            .register(custom_contract("leaf", vec![field_dependency.clone()]))
            .expect("leaf descriptor");
        operators
            .register(custom_contract("parent", vec![leaf_dependency.clone()]))
            .expect("parent descriptor");
        let checked = operators
            .check_expr(Expr::Call {
                name: "parent".to_string(),
                args: vec![integer(1)],
            })
            .expect("transitive descriptor closure");
        let closure = checked
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().0.as_str())
            .collect::<Vec<_>>();
        assert_eq!(closure, vec!["leaf", "parent"]);
        assert_eq!(
            checked
                .referenced_fields()
                .iter()
                .map(|field| field.0.as_str())
                .collect::<Vec<_>>(),
            vec!["1d:open"]
        );

        let mut missing = OperatorRegistry::empty_for_tests();
        missing
            .register(custom_contract("parent", vec![leaf_dependency.clone()]))
            .expect("forward dependency is checked at construction");
        assert!(matches!(
            missing.check_expr(Expr::Call {
                name: "parent".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::UnknownOperator { ref name }) if name == "leaf"
        ));

        let mut cyclic = OperatorRegistry::empty_for_tests();
        cyclic
            .register(custom_contract(
                "left",
                vec![OperatorDep {
                    kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("right")),
                    reference: "kernel".to_string(),
                }],
            ))
            .expect("forward dependency");
        cyclic
            .register(custom_contract(
                "right",
                vec![OperatorDep {
                    kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("left")),
                    reference: "kernel".to_string(),
                }],
            ))
            .expect("cycle is checked only when referenced");
        assert!(matches!(
            cyclic.check_expr(Expr::Call {
                name: "left".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail }) if detail.contains("cycle")
        ));

        let mut duplicate = OperatorRegistry::empty_for_tests();
        duplicate
            .register(custom_contract(
                "duplicate",
                vec![field_dependency.clone(), field_dependency],
            ))
            .expect("duplicate dependency is checked when referenced");
        assert!(matches!(
            duplicate.check_expr(Expr::Call {
                name: "duplicate".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail })
                if detail.contains("duplicate dependency rows")
        ));

        let mut conflicting = OperatorRegistry::empty_for_tests();
        conflicting
            .register(custom_contract(
                "conflicting",
                vec![
                    OperatorDep {
                        kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
                        reference: "first-owner".to_string(),
                    },
                    OperatorDep {
                        kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
                        reference: "second-owner".to_string(),
                    },
                ],
            ))
            .expect("conflicting dependency is checked when referenced");
        assert!(matches!(
            conflicting.check_expr(Expr::Call {
                name: "conflicting".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail })
                if detail.contains("conflicting dependency rows")
        ));
    }

    #[test]
    fn cr201_q1_checked_frequency_propagation() {
        let operators = registry();
        let checked = crate::parser::parse_checked_expression(
            "abs(ts_delay(1q:equity_parent_q, 4)) + 1e-12",
            &operators,
        )
        .expect("pure-Q1 expression checks");
        assert_eq!(checked.root_frequency(), Frequency::Q1);
        assert_eq!(checked.root_type(), ValueType::Scalar);

        let mixed =
            crate::parser::parse_checked_expression("1q:equity_parent_q + 1d:close", &operators);
        assert!(matches!(
            mixed,
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::D1,
            })
        ));

        let aligned = crate::parser::parse_checked_expression(
            "align(1q:equity_parent_q, asof_prev_quarter_v1, 1d)",
            &operators,
        )
        .expect("declared Q1 to D1 alignment checks");
        assert_eq!(aligned.root_frequency(), Frequency::D1);

        for target in ["1w", "1mn"] {
            let expression = format!("align(1q:equity_parent_q, asof_prev_quarter_v1, {target})");
            assert!(matches!(
                crate::parser::parse_checked_expression(&expression, &operators),
                Err(FactorError::FrequencyGuardrail {
                    from: Frequency::Q1,
                    to: Frequency::W1 | Frequency::MN1,
                })
            ));
        }

        assert!(matches!(
            crate::parser::parse_checked_expression(
                "align(1q:equity_parent_q, asof_prev_quarter_v1, 1q)",
                &operators,
            ),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::Q1,
            })
        ));

        for unsupported in ["align(1d:close, asof_prev_quarter_v1, 1y)", "1y:close"] {
            assert!(matches!(
                crate::parser::parse_checked_expression(unsupported, &operators),
                Err(FactorError::Parse { .. })
            ));
        }
    }
}
