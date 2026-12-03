//! Netting (L3-P4, cr-l3-009 A-05).

use crate::align::AlignedBook;
use crate::error::PortfolioError;
use alfars_core::ids::InstrumentId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMode {
    Net,
    ExplicitNoMerge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictAction {
    Reject,
    PriorityWins,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MergeRule {
    pub mode: MergeMode,
    pub priority: Vec<String>,
    pub conflict: ConflictAction,
}

impl MergeRule {
    pub fn new(mode: MergeMode, priority: Vec<String>, conflict: ConflictAction) -> Self {
        Self {
            mode,
            priority,
            conflict,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NetInstruction {
    pub instrument: InstrumentId,
    pub net_quantity: f64,
    pub contributors: Vec<String>,
    /// book/strategy name -> quantity rows (spec §1.6; consumed by the
    /// portfolio view structure, cr-049).
    pub structure: Vec<(String, f64)>,
    pub mode: MergeMode,
}

pub fn merge_net(
    aligned: &[AlignedBook],
    rule: &MergeRule,
) -> Result<Vec<NetInstruction>, PortfolioError> {
    // Build per-instrument contributor rows (book name = fingerprint prefix).
    let mut rows: std::collections::BTreeMap<InstrumentId, Vec<(String, f64)>> =
        std::collections::BTreeMap::new();
    for (book_idx, book) in aligned.iter().enumerate() {
        let name = format!("book{book_idx}");
        for (id, q) in &book.positions {
            rows.entry(*id).or_default().push((name.clone(), *q));
        }
    }
    let mut out = Vec::new();
    for (id, contributors) in rows {
        match rule.mode {
            MergeMode::ExplicitNoMerge => {
                for (name, q) in contributors {
                    out.push(NetInstruction {
                        instrument: id,
                        net_quantity: q,
                        contributors: vec![name.clone()],
                        structure: vec![(name, q)],
                        mode: MergeMode::ExplicitNoMerge,
                    });
                }
            }
            MergeMode::Net => {
                if contributors.len() > 1 {
                    match rule.conflict {
                        ConflictAction::Reject => {
                            return Err(PortfolioError::MergeConflict { instrument: id });
                        }
                        ConflictAction::PriorityWins => {
                            let mut best = contributors[0].clone();
                            for c in contributors.iter().skip(1) {
                                let rank = |name: &str| {
                                    rule.priority
                                        .iter()
                                        .position(|p| p == name)
                                        .unwrap_or(usize::MAX)
                                };
                                if rank(&c.0) < rank(&best.0) {
                                    best = c.clone();
                                }
                            }
                            out.push(NetInstruction {
                                instrument: id,
                                net_quantity: best.1,
                                structure: vec![best.clone()],
                                contributors: vec![best.0],
                                mode: MergeMode::Net,
                            });
                        }
                    }
                } else {
                    let (name, q) = contributors[0].clone();
                    out.push(NetInstruction {
                        instrument: id,
                        net_quantity: q,
                        contributors: vec![name.clone()],
                        structure: vec![(name, q)],
                        mode: MergeMode::Net,
                    });
                }
            }
        }
    }
    Ok(out)
}
