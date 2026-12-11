//! Immutable path-copy B-tree query index, cursor codec, and synchronous Parquet leaf reader
//! (`→ {types, parquet_io}`, zero `store` / `fs_adapter` / `legacy` deps).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use alfars_contracts::domain_ids::warehouse::{WarehouseArtifactId, WarehouseForeignId};
use alfars_persistence::PersistenceError;

use crate::parquet_io::{decode_query_index_storage, read_query_leaf_entries};
use crate::types::{
    Canonical, FactorWarehouseConfig, FamilyQueryIndexCursor, FamilyQueryIndexCursorInner,
    FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode, FamilyQueryIndexNodeEncoder,
    FamilyQueryIndexPage, NamespaceHeadRecord, QUERY_INDEX_FANOUT, QUERY_INDEX_SPLIT,
    QueryIndexInsertResult, StoredQueryIndexNode, WAREHOUSE_FORMAT_VERSION,
    WarehouseArtifactManifest, WarehouseCursor, WarehouseCursorInner, WarehouseQuery, WarehouseRow,
    content_path, hex_digest, integrity, validate_query_index_key, validate_query_index_value,
    validate_sha256_hex,
};

pub(crate) type FamilyIndexRefValidator<'a> =
    &'a mut dyn FnMut(FamilyQueryIndexKind, &[u8], &[u8]) -> Result<(), PersistenceError>;

#[derive(Clone, Copy)]
pub(crate) struct QueryIndexContext<'a> {
    pub(crate) canonical_root: &'a Path,
    pub(crate) max_artifact_bytes: u64,
    pub(crate) max_query_rows: usize,
}

impl QueryIndexContext<'_> {
    pub(crate) fn index_object_path(&self, id: &WarehouseArtifactId) -> std::path::PathBuf {
        content_path(&self.canonical_root.join("objects/index"), id.as_str())
    }
}

pub(crate) fn initial_query_seek_key(query: &WarehouseQuery) -> Option<Vec<u8>> {
    if let Some(subject_id) = query.subject_id.as_deref() {
        let mut prefix = subject_id.as_bytes().to_vec();
        if let Some(entity_kind) = query.entity_kind {
            prefix.extend_from_slice(&entity_kind.tag().to_be_bytes());
        }
        // Dependency-reverse keys append either the entity-kind tag or the
        // entity id. A zero byte after the selected prefix is strictly before
        // every canonical continuation while still seeking past unrelated
        // subjects.
        prefix.push(0);
        return Some(prefix);
    }
    match (query.entity_kind, query.entity_id.as_deref()) {
        (Some(entity_kind), Some(entity_id)) => {
            let mut prefix = entity_kind.tag().to_be_bytes().to_vec();
            prefix.extend_from_slice(entity_id.as_bytes());
            // Entity keys continue with a lowercase-hex publication id.
            prefix.push(0);
            Some(prefix)
        }
        _ => None,
    }
}

pub(crate) struct LocalQueryIndexBuilder<'a> {
    pub(crate) ctx: QueryIndexContext<'a>,
    pub(crate) staged: HashMap<String, FamilyQueryIndexNode>,
    pub(crate) committed: RefCell<HashMap<String, FamilyQueryIndexNode>>,
}

impl LocalQueryIndexBuilder<'_> {
    pub(crate) fn read(
        &self,
        id: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
    ) -> Result<FamilyQueryIndexNode, PersistenceError> {
        if let Some(node) = self.staged.get(id.as_str()) {
            if node.kind != kind {
                return Err(integrity("staged query node belongs to another index kind"));
            }
            return Ok(node.clone());
        }
        if let Some(node) = self.committed.borrow().get(id.as_str()) {
            if node.kind != kind {
                return Err(integrity("cached query node belongs to another index kind"));
            }
            return Ok(node.clone());
        }
        let node = read_committed_query_node(self.ctx, id, kind)?;
        self.committed
            .borrow_mut()
            .insert(id.as_str().to_string(), node.clone());
        Ok(node)
    }

    fn first_key(
        &self,
        node: &FamilyQueryIndexNode,
        kind: FamilyQueryIndexKind,
    ) -> Result<Vec<u8>, PersistenceError> {
        if node.kind != kind || node.subtree_entry_count == 0 {
            return Err(integrity("query-index node has no first key"));
        }
        if node.level == 0 {
            return node
                .ordered_keys
                .first()
                .cloned()
                .ok_or_else(|| integrity("query-index leaf is empty"));
        }
        let child = self.read(
            node.ordered_children
                .first()
                .ok_or_else(|| integrity("query-index branch is empty"))?,
            kind,
        )?;
        if child.level.checked_add(1) != Some(node.level) || child.subtree_entry_count == 0 {
            return Err(integrity("query-index first-child level/count is invalid"));
        }
        self.first_key(&child, kind)
    }

    pub(crate) fn store(
        &mut self,
        node: FamilyQueryIndexNode,
    ) -> Result<StoredQueryIndexNode, PersistenceError> {
        node.validate()?;
        let first_key = self.first_key(&node, node.kind)?;
        let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
        let id = WarehouseArtifactManifest::plan(&encoder, self.ctx.max_artifact_bytes)?.id;
        if let Some(existing) = self.staged.insert(id.as_str().to_string(), node.clone())
            && existing != node
        {
            return Err(PersistenceError::Collision(
                "query-index node id maps to different content".to_string(),
            ));
        }
        Ok(StoredQueryIndexNode {
            id,
            node,
            first_key,
        })
    }
}

pub(crate) fn insert_local_query_index_entry(
    builder: &mut LocalQueryIndexBuilder<'_>,
    node_id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    key: &[u8],
    value: &[u8],
    replace: bool,
) -> Result<QueryIndexInsertResult, PersistenceError> {
    let node = builder.read(node_id, kind)?;
    if node.level == 0 {
        let mut keys = node.ordered_keys;
        let mut values = node.ordered_values;
        match keys.binary_search_by(|candidate| candidate.as_slice().cmp(key)) {
            Ok(index) => {
                if values[index] == value {
                    let first_key = keys
                        .first()
                        .cloned()
                        .ok_or_else(|| integrity("query-index leaf is empty"))?;
                    return Ok(QueryIndexInsertResult::Single(StoredQueryIndexNode {
                        id: node_id.clone(),
                        first_key,
                        node: FamilyQueryIndexNode::leaf(kind, keys, values)?,
                    }));
                }
                if !replace {
                    return Err(PersistenceError::Collision(
                        "append-only query-index key already has another value".to_string(),
                    ));
                }
                values[index] = value.to_vec();
            }
            Err(index) => {
                keys.insert(index, key.to_vec());
                values.insert(index, value.to_vec());
            }
        }
        if keys.len() <= QUERY_INDEX_FANOUT {
            return builder
                .store(FamilyQueryIndexNode::leaf(kind, keys, values)?)
                .map(QueryIndexInsertResult::Single);
        }
        let right_keys = keys.split_off(QUERY_INDEX_SPLIT);
        let right_values = values.split_off(QUERY_INDEX_SPLIT);
        let left = builder.store(FamilyQueryIndexNode::leaf(kind, keys, values)?)?;
        let right = builder.store(FamilyQueryIndexNode::leaf(kind, right_keys, right_values)?)?;
        return Ok(QueryIndexInsertResult::Split { left, right });
    }

    let child_index = node
        .ordered_keys
        .partition_point(|separator| key >= separator.as_slice());
    let child_id = node
        .ordered_children
        .get(child_index)
        .ok_or_else(|| integrity("query-index branch child is missing"))?;
    let child_result =
        insert_local_query_index_entry(builder, child_id, kind, key, value, replace)?;
    let mut children = node.ordered_children;
    match child_result {
        QueryIndexInsertResult::Single(child) => children[child_index] = child.id,
        QueryIndexInsertResult::Split { left, right } => {
            children[child_index] = left.id;
            children.insert(child_index + 1, right.id);
        }
    }
    if children.len() <= QUERY_INDEX_FANOUT {
        return build_local_query_index_branch(builder, kind, node.level, children)
            .map(QueryIndexInsertResult::Single);
    }
    if children.len() != QUERY_INDEX_FANOUT + 1 {
        return Err(integrity("query-index branch overflow is noncanonical"));
    }
    let right_children = children.split_off(QUERY_INDEX_SPLIT);
    let left = build_local_query_index_branch(builder, kind, node.level, children)?;
    let right = build_local_query_index_branch(builder, kind, node.level, right_children)?;
    Ok(QueryIndexInsertResult::Split { left, right })
}

pub(crate) fn build_local_query_index_branch(
    builder: &mut LocalQueryIndexBuilder<'_>,
    kind: FamilyQueryIndexKind,
    level: u16,
    children: Vec<WarehouseArtifactId>,
) -> Result<StoredQueryIndexNode, PersistenceError> {
    if children.len() < 2 || children.len() > QUERY_INDEX_FANOUT {
        return Err(integrity(
            "query-index branch child count is outside 2..=128",
        ));
    }
    let mut separators = Vec::with_capacity(children.len() - 1);
    let mut subtree_entry_count = 0u64;
    let mut first_key = None;
    for (index, child_id) in children.iter().enumerate() {
        let child = builder.read(child_id, kind)?;
        if child.level.checked_add(1) != Some(level) || child.subtree_entry_count == 0 {
            return Err(integrity("query-index branch child level/count is invalid"));
        }
        let child_first = builder.first_key(&child, kind)?;
        if index == 0 {
            first_key = Some(child_first);
        } else {
            separators.push(child_first);
        }
        subtree_entry_count = subtree_entry_count
            .checked_add(child.subtree_entry_count)
            .ok_or_else(|| integrity("query-index subtree count overflow"))?;
    }
    let branch =
        FamilyQueryIndexNode::branch(kind, level, separators, children, subtree_entry_count)?;
    let mut stored = builder.store(branch)?;
    stored.first_key = first_key.ok_or_else(|| integrity("query-index branch is empty"))?;
    Ok(stored)
}

pub(crate) fn read_committed_query_node(
    ctx: QueryIndexContext<'_>,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
) -> Result<FamilyQueryIndexNode, PersistenceError> {
    let path = ctx.index_object_path(id);
    let (node, _, _) = decode_query_index_storage(&path, id, ctx.max_artifact_bytes)?;
    if node.kind != kind {
        return Err(integrity("query-index node kind does not match root"));
    }
    Ok(node)
}

#[derive(Debug)]
pub(crate) struct QueryTreeSummary {
    first_key: Option<Vec<u8>>,
    level: u16,
    entry_count: u64,
}

pub(crate) fn validate_committed_query_tree(
    ctx: QueryIndexContext<'_>,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
) -> Result<QueryTreeSummary, PersistenceError> {
    let node = read_committed_query_node(ctx, id, kind)?;
    if node.level == 0 {
        return Ok(QueryTreeSummary {
            first_key: node.ordered_keys.first().cloned(),
            level: 0,
            entry_count: node.subtree_entry_count,
        });
    }
    let mut summaries = Vec::with_capacity(node.ordered_children.len());
    for child in &node.ordered_children {
        summaries.push(validate_committed_query_tree(ctx, child, kind)?);
    }
    if summaries.iter().any(|summary| {
        summary.level.checked_add(1) != Some(node.level)
            || summary.entry_count == 0
            || summary.first_key.is_none()
    }) {
        return Err(integrity("query-index child level/count is invalid"));
    }
    let separators = summaries
        .iter()
        .skip(1)
        .map(|summary| {
            summary
                .first_key
                .clone()
                .ok_or_else(|| integrity("query-index child first key is missing"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entry_count = summaries.iter().try_fold(0u64, |total, summary| {
        total
            .checked_add(summary.entry_count)
            .ok_or_else(|| integrity("query-index subtree count overflow"))
    })?;
    if separators != node.ordered_keys || entry_count != node.subtree_entry_count {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(QueryTreeSummary {
        first_key: summaries[0].first_key.clone(),
        level: node.level,
        entry_count,
    })
}

pub(crate) fn collect_staged_query_nodes(
    current: &WarehouseArtifactId,
    staged: &HashMap<String, FamilyQueryIndexNode>,
    reachable: &mut HashSet<String>,
) -> Result<(), PersistenceError> {
    let Some(node) = staged.get(current.as_str()) else {
        return Ok(());
    };
    if !reachable.insert(current.as_str().to_string()) {
        return Ok(());
    }
    for child in &node.ordered_children {
        collect_staged_query_nodes(child, staged, reachable)?;
    }
    Ok(())
}

pub(crate) fn validate_query(
    query: &WarehouseQuery,
    config: &FactorWarehouseConfig,
) -> Result<(), PersistenceError> {
    if query.limit == 0 || query.limit > config.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query limit is outside the configured bound".to_string(),
        ));
    }
    for (value, name) in [
        (query.entity_id.as_deref(), "entity id"),
        (query.subject_id.as_deref(), "subject id"),
        (query.family_id.as_deref(), "family id"),
        (query.cohort_id.as_deref(), "cohort id"),
    ] {
        if let Some(value) = value {
            validate_sha256_hex(value, name)?;
        }
    }
    if query.entity_id.is_some() && query.subject_id.is_some() {
        return Err(integrity(
            "entity_id and subject_id query filters are mutually exclusive",
        ));
    }
    Ok(())
}

pub(crate) fn selected_generic_root<'a>(
    query: &WarehouseQuery,
    head: &'a NamespaceHeadRecord,
) -> Result<(FamilyQueryIndexKind, &'a WarehouseArtifactId), PersistenceError> {
    if query.entity_id.is_some() && query.subject_id.is_some() {
        return Err(integrity(
            "entity_id and subject_id query filters are mutually exclusive",
        ));
    }
    Ok(if query.entity_id.is_some() {
        (
            FamilyQueryIndexKind::EntityLookup,
            &head.query_roots.entity_lookup,
        )
    } else if query.subject_id.is_some() {
        (
            FamilyQueryIndexKind::DependencyReverse,
            &head.query_roots.dependency_reverse,
        )
    } else {
        (
            FamilyQueryIndexKind::PublicationOrder,
            &head.query_roots.publication_order,
        )
    })
}

pub(crate) fn warehouse_query_fingerprint(
    query: &WarehouseQuery,
    namespace: &str,
    head: &NamespaceHeadRecord,
    kind: FamilyQueryIndexKind,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-query-cursor\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.string(namespace)?;
    canonical.u16(kind.tag());
    match query.entity_kind {
        Some(entity_kind) => {
            canonical.u8(1);
            canonical.u16(entity_kind.tag());
        }
        None => canonical.u8(0),
    }
    canonical.option_string(query.entity_id.as_deref())?;
    canonical.option_string(query.subject_id.as_deref())?;
    canonical.option_string(query.family_id.as_deref())?;
    canonical.option_string(query.cohort_id.as_deref())?;
    canonical.string(&head.deterministic_fingerprint)?;
    Ok(hex_digest(canonical.finish()))
}

pub(crate) fn row_matches_query(
    row: &WarehouseRow,
    query: &WarehouseQuery,
) -> Result<bool, PersistenceError> {
    row.validate_published()?;
    Ok(query.entity_kind.is_none_or(|kind| row.entity_kind == kind)
        && query
            .entity_id
            .as_deref()
            .is_none_or(|id| row.entity_id == id)
        && query
            .subject_id
            .as_deref()
            .is_none_or(|id| row.subject_id == id)
        && query
            .family_id
            .as_deref()
            .is_none_or(|id| row.family_id.as_deref() == Some(id))
        && query
            .cohort_id
            .as_deref()
            .is_none_or(|id| row.cohort_id.as_deref() == Some(id)))
}

pub(crate) fn row_query_key(row: &WarehouseRow, query: &WarehouseQuery) -> Vec<u8> {
    let mut key = Vec::new();
    if query.entity_id.is_some() {
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
    } else if query.subject_id.is_some() {
        key.extend_from_slice(row.subject_id.as_bytes());
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
    } else {
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(&row.event_sequence.to_be_bytes());
    }
    key
}

impl WarehouseCursor {
    pub(crate) fn key(&self) -> Vec<u8> {
        match &self.inner {
            WarehouseCursorInner::Publication {
                publication_id,
                ordinal,
                entity_kind,
                entity_id,
                event_sequence,
                ..
            } => {
                let mut key = publication_id.as_bytes().to_vec();
                key.extend_from_slice(&ordinal.to_be_bytes());
                key.extend_from_slice(&entity_kind.tag().to_be_bytes());
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(&event_sequence.to_be_bytes());
                key
            }
            WarehouseCursorInner::DependencyReverse {
                subject_id,
                entity_kind,
                entity_id,
                publication_id,
                ordinal,
                ..
            } => {
                let mut key = subject_id.as_bytes().to_vec();
                key.extend_from_slice(&entity_kind.tag().to_be_bytes());
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(publication_id.as_bytes());
                key.extend_from_slice(&ordinal.to_be_bytes());
                key
            }
            WarehouseCursorInner::EntityLookup {
                entity_kind,
                entity_id,
                publication_id,
                ordinal,
                ..
            } => {
                let mut key = entity_kind.tag().to_be_bytes().to_vec();
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(publication_id.as_bytes());
                key.extend_from_slice(&ordinal.to_be_bytes());
                key
            }
        }
    }

    pub(crate) fn kind(&self) -> FamilyQueryIndexKind {
        match &self.inner {
            WarehouseCursorInner::Publication { .. } => FamilyQueryIndexKind::PublicationOrder,
            WarehouseCursorInner::DependencyReverse { .. } => {
                FamilyQueryIndexKind::DependencyReverse
            }
            WarehouseCursorInner::EntityLookup { .. } => FamilyQueryIndexKind::EntityLookup,
        }
    }

    pub(crate) fn query_fingerprint(&self) -> &str {
        match &self.inner {
            WarehouseCursorInner::Publication {
                query_fingerprint, ..
            }
            | WarehouseCursorInner::DependencyReverse {
                query_fingerprint, ..
            }
            | WarehouseCursorInner::EntityLookup {
                query_fingerprint, ..
            } => query_fingerprint,
        }
    }
}

pub(crate) fn cursor_for_row(
    row: &WarehouseRow,
    query: &WarehouseQuery,
    query_fingerprint: String,
) -> WarehouseCursor {
    if query.entity_id.is_some() {
        WarehouseCursor {
            inner: WarehouseCursorInner::EntityLookup {
                query_fingerprint,
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
            },
        }
    } else if query.subject_id.is_some() {
        WarehouseCursor {
            inner: WarehouseCursorInner::DependencyReverse {
                query_fingerprint,
                subject_id: row.subject_id.clone(),
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
            },
        }
    } else {
        WarehouseCursor {
            inner: WarehouseCursorInner::Publication {
                query_fingerprint,
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                event_sequence: row.event_sequence,
            },
        }
    }
}

pub(crate) fn query_family_index_root(
    ctx: QueryIndexContext<'_>,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_fingerprint: &str,
    after: Option<&FamilyQueryIndexCursor>,
    limit: usize,
    validate_ref: FamilyIndexRefValidator<'_>,
) -> Result<FamilyQueryIndexPage, PersistenceError> {
    if limit == 0 || limit > ctx.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query-index limit is outside the configured bound".to_string(),
        ));
    }
    if let Some(cursor) = after {
        if cursor.inner.kind != kind || cursor.inner.query_fingerprint != query_fingerprint {
            return Err(integrity(
                "query-index cursor does not bind the exact family, kind, and head",
            ));
        }
        validate_query_index_key(kind, &cursor.inner.exclusive_key)?;
    }
    query_family_index_root_after_key(
        ctx,
        root,
        kind,
        query_fingerprint,
        after.map(|cursor| cursor.inner.exclusive_key.as_slice()),
        limit,
        validate_ref,
    )
}

pub(crate) fn query_family_index_root_after_key(
    ctx: QueryIndexContext<'_>,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_fingerprint: &str,
    exclusive_key: Option<&[u8]>,
    limit: usize,
    validate_ref: FamilyIndexRefValidator<'_>,
) -> Result<FamilyQueryIndexPage, PersistenceError> {
    if limit == 0 || limit > ctx.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query-index limit is outside the configured bound".to_string(),
        ));
    }
    let wanted = limit.saturating_add(1);
    let mut entries = Vec::with_capacity(wanted);
    collect_query_index_entries(ctx, root, kind, exclusive_key, wanted, &mut entries)?;
    let next = if entries.len() > limit {
        entries.truncate(limit);
        entries.last().map(|entry| FamilyQueryIndexCursor {
            inner: FamilyQueryIndexCursorInner {
                query_fingerprint: query_fingerprint.to_string(),
                kind,
                exclusive_key: entry.key.clone(),
            },
        })
    } else {
        None
    };
    for entry in &entries {
        validate_ref(kind, &entry.key, &entry.value)?;
    }
    Ok(FamilyQueryIndexPage { entries, next })
}

pub(crate) fn family_query_fingerprint(
    namespace: &str,
    family_id: &WarehouseForeignId,
    kind: FamilyQueryIndexKind,
    head_fingerprint: &str,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.family-query-index-cursor\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.string(namespace)?;
    canonical.string(family_id.as_str())?;
    canonical.u16(kind.tag());
    canonical.string(head_fingerprint)?;
    Ok(hex_digest(canonical.finish()))
}

fn collect_query_index_leaf_ids(
    ctx: QueryIndexContext<'_>,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
    candidate_count: &mut usize,
    out: &mut Vec<WarehouseArtifactId>,
) -> Result<(), PersistenceError> {
    if *candidate_count >= wanted {
        return Ok(());
    }
    let node = read_committed_query_node(ctx, id, kind)?;
    if node.level == 0 {
        let start = after.map_or(0, |key| {
            node.ordered_keys
                .partition_point(|candidate| candidate.as_slice() <= key)
        });
        let available = node.ordered_keys.len().saturating_sub(start);
        if available > 0 {
            out.push(id.clone());
            *candidate_count = candidate_count.saturating_add(available);
        }
        return Ok(());
    }
    let start = after.map_or(0, |key| {
        node.ordered_keys
            .partition_point(|separator| key >= separator.as_slice())
    });
    for child in node.ordered_children.iter().skip(start) {
        collect_query_index_leaf_ids(ctx, child, kind, after, wanted, candidate_count, out)?;
        if *candidate_count >= wanted {
            break;
        }
    }
    Ok(())
}

pub(crate) fn collect_generic_query_entries_parquet(
    ctx: QueryIndexContext<'_>,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if !matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        return Err(integrity("Parquet generic query selected a non-row index"));
    }
    let mut candidate_count = 0usize;
    let mut leaves = Vec::new();
    collect_query_index_leaf_ids(
        ctx,
        root,
        kind,
        after,
        wanted,
        &mut candidate_count,
        &mut leaves,
    )?;
    let mut entries = Vec::with_capacity(wanted.min(candidate_count));
    for leaf in leaves {
        let path = ctx.index_object_path(&leaf);
        let remaining = wanted.saturating_sub(entries.len());
        let leaf_entries = read_query_leaf_entries(&path, after, remaining)?;
        entries.extend(leaf_entries);
        if entries.len() == wanted {
            break;
        }
    }
    if entries.len() > wanted || entries.windows(2).any(|pair| pair[0].key >= pair[1].key) {
        return Err(integrity(
            "Parquet query-index rows are unbounded, duplicate, or unordered",
        ));
    }
    for entry in &entries {
        validate_query_index_key(kind, &entry.key)?;
        validate_query_index_value(kind, &entry.value)?;
    }
    Ok(entries)
}

pub(crate) fn collect_query_index_entries(
    ctx: QueryIndexContext<'_>,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
    out: &mut Vec<FamilyQueryIndexEntry>,
) -> Result<(), PersistenceError> {
    if out.len() >= wanted {
        return Ok(());
    }
    let node = read_committed_query_node(ctx, id, kind)?;
    if node.level == 0 {
        let start = after.map_or(0, |key| {
            node.ordered_keys
                .partition_point(|candidate| candidate.as_slice() <= key)
        });
        for (key, value) in node
            .ordered_keys
            .iter()
            .zip(&node.ordered_values)
            .skip(start)
        {
            if out.len() == wanted {
                break;
            }
            out.push(FamilyQueryIndexEntry {
                key: key.clone(),
                value: value.clone(),
            });
        }
        return Ok(());
    }
    let start = after.map_or(0, |key| {
        node.ordered_keys
            .partition_point(|separator| key >= separator.as_slice())
    });
    for (index, child) in node.ordered_children.iter().enumerate().skip(start) {
        collect_query_index_entries(
            ctx,
            child,
            kind,
            if index == start { after } else { None },
            wanted,
            out,
        )?;
        if out.len() == wanted {
            break;
        }
    }
    Ok(())
}

pub(crate) fn lookup_query_index_entry(
    ctx: QueryIndexContext<'_>,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<Option<Vec<u8>>, PersistenceError> {
    validate_query_index_key(kind, key)?;
    let mut current = root.clone();
    loop {
        let node = read_committed_query_node(ctx, &current, kind)?;
        if node.level == 0 {
            return Ok(node
                .ordered_keys
                .binary_search_by(|candidate| candidate.as_slice().cmp(key))
                .ok()
                .map(|index| node.ordered_values[index].clone()));
        }
        let child_index = node
            .ordered_keys
            .partition_point(|separator| key >= separator.as_slice());
        current = node
            .ordered_children
            .get(child_index)
            .cloned()
            .ok_or_else(|| integrity("query-index branch child is missing"))?;
    }
}
