//! Deterministic MineRun search execution shared by Lab-owned inputs.

use std::collections::HashMap;

use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_expression};

use super::gp::{GpSource, GpSourceConfig};
use super::{
    CandidateExpr, CheckedFitnessEvaluator, ExprSource, MineCandidateScore,
    MineEquivalenceDisposition, MineEquivalenceEvidence, MineError, MineGpExecutionDecl,
    MineRunRequest, MineScoreEvidence, MineScoreRejection, ResourceBudget, SimplifyDecl, SourceCtx,
};

pub struct GpSearchResult {
    pub declaration: MineGpExecutionDecl,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

pub struct ExternalSearchResult {
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

struct CandidateDraft {
    candidate: CandidateExpr,
    tree: CheckedExpr,
    canonical: String,
    generation: u64,
    ordinal: u64,
    train: MineScoreEvidence,
    equivalence: MineEquivalenceEvidence,
}

type FinalizedDrafts = (Vec<MineCandidateScore>, Vec<(String, f64)>, u64);

pub fn run_gp_search(
    task_id: &str,
    request: &MineRunRequest,
    seed: u64,
    train: Box<dyn CheckedFitnessEvaluator>,
    validation: &dyn CheckedFitnessEvaluator,
) -> Result<GpSearchResult, MineError> {
    request.validate().map_err(|_| MineError::Internal)?;
    let declaration = gp_execution_decl(request, seed)?;
    let population = declaration.population_size as usize;
    let generations = declaration.max_generations as usize;
    let budget = usize::try_from(request.budget).map_err(|_| MineError::BudgetExceeded)?;
    let estimated_bytes = population
        .checked_mul(generations)
        .and_then(|evaluations| evaluations.checked_mul(4096))
        .and_then(|bytes| bytes.checked_add(population.checked_mul(8192)?))
        .ok_or(MineError::BudgetExceeded)?;
    if estimated_bytes > request.max_task_allocation_bytes as usize {
        return Err(MineError::BudgetExceeded);
    }
    let config = GpSourceConfig {
        population_size: population,
        max_generations: generations,
        operators: declaration.operators.clone(),
        terminals: declaration.terminals.clone(),
        max_depth: declaration.max_depth as usize,
        tournament_size: declaration.tournament_size as usize,
        elitism: declaration.elitism as usize,
        crossover_rate: declaration.crossover_rate,
        mutation_rate: declaration.mutation_rate,
        seed: Some(seed),
        stall_generations: declaration.stall_generations as usize,
    };
    let mut source = GpSource::new(task_id.to_string(), config, seed, train)?;
    let context = SourceCtx {
        seed,
        budget: ResourceBudget {
            core_hours: None,
            max_requests: Some(budget),
            max_batches: Some(generations),
            used_core_hours: 0.0,
            used_requests: 0,
            used_batches: 0,
        },
    };
    let registry = OperatorRegistry::platform();
    let mut drafts = Vec::new();
    drafts
        .try_reserve_exact(population.saturating_mul(generations))
        .map_err(|_| MineError::BudgetExceeded)?;
    let mut ordinal = 0u64;
    for generation_index in 0..generations {
        let batch = source.next_candidates(&context)?;
        if batch.is_empty() {
            break;
        }
        let mut batch_has_measured = false;
        for candidate in batch {
            let generation = metadata_u64(&candidate, "generation").unwrap_or(0);
            let score = metadata_f64(&candidate, "signed_train_rank_ic");
            let measured_dates = metadata_u64(&candidate, "measured_dates").unwrap_or(0);
            let tree = parse_checked_expression(&candidate.expression, &registry)
                .map_err(|_| MineError::Internal)?;
            let canonical = tree.canonical().to_string();
            let train = match score {
                Some(score) if score.is_finite() && measured_dates > 0 => {
                    batch_has_measured = true;
                    MineScoreEvidence::Measured {
                        signed_mean_rank_ic: score,
                        measured_dates,
                    }
                }
                Some(_) if measured_dates == 0 => MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NoEligibleDates,
                },
                Some(_) => MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NonFiniteDatedRankIc,
                },
                None => MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::EvaluationError,
                },
            };
            drafts.push(CandidateDraft {
                candidate,
                tree,
                canonical: canonical.clone(),
                generation,
                ordinal,
                train,
                equivalence: MineEquivalenceEvidence {
                    disposition: MineEquivalenceDisposition::Distinct,
                    canonical_representative: canonical,
                    numeric_representative: None,
                    similarity: None,
                },
            });
            ordinal += 1;
        }
        if generation_index == 0 && !batch_has_measured {
            break;
        }
    }

    let mut canonical_representatives = HashMap::<String, usize>::new();
    let mut unique = Vec::new();
    for index in 0..drafts.len() {
        if let Some(representative) = canonical_representatives.get(&drafts[index].canonical) {
            drafts[index].equivalence = MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::CanonicalDuplicate,
                canonical_representative: drafts[*representative].canonical.clone(),
                numeric_representative: None,
                similarity: None,
            };
        } else {
            canonical_representatives.insert(drafts[index].canonical.clone(), index);
            unique.push(index);
        }
    }
    unique.sort_by(|left, right| drafts[*left].canonical.cmp(&drafts[*right].canonical));
    let mut numeric_representatives = Vec::<usize>::new();
    for index in unique {
        let mut equivalent = None;
        for representative in &numeric_representatives {
            if let Some(similarity) = source
                .numeric_similarity(&drafts[*representative].tree, &drafts[index].tree)?
                .filter(|similarity| similarity.abs() >= 0.95)
            {
                equivalent = Some((*representative, similarity));
                break;
            }
        }
        if let Some((representative, similarity)) = equivalent {
            drafts[index].equivalence = MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::NumericEquivalent,
                canonical_representative: drafts[index].canonical.clone(),
                numeric_representative: Some(drafts[representative].canonical.clone()),
                similarity: Some(similarity),
            };
        } else {
            numeric_representatives.push(index);
        }
    }

    let mut selected = numeric_representatives
        .into_iter()
        .filter_map(|index| {
            drafts[index]
                .train
                .signed_score()
                .map(|score| (index, score.abs()))
        })
        .collect::<Vec<_>>();
    selected.sort_by(|(left, left_score), (right, right_score)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| drafts[*left].canonical.cmp(&drafts[*right].canonical))
    });
    selected.truncate(population);
    let mut validation_evidence = HashMap::new();
    for &(index, _) in &selected {
        let (score, measured_dates) = validation.fitness_evidence(&drafts[index].tree)?;
        let evidence = if score.is_finite() && measured_dates > 0 {
            MineScoreEvidence::Measured {
                signed_mean_rank_ic: score,
                measured_dates: measured_dates as u64,
            }
        } else {
            MineScoreEvidence::Rejected {
                reason: if measured_dates == 0 {
                    MineScoreRejection::NoEligibleDates
                } else {
                    MineScoreRejection::NonFiniteDatedRankIc
                },
            }
        };
        validation_evidence.insert(index, evidence);
    }

    let validation_evaluations = selected.len() as u64;
    let train_evaluations = drafts.len() as u64;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(drafts.len())
        .map_err(|_| MineError::BudgetExceeded)?;
    for (index, draft) in drafts.into_iter().enumerate() {
        scores.push(MineCandidateScore {
            expression: draft.candidate.expression,
            canonical_expression: draft.canonical,
            provenance: draft.candidate.provenance,
            generation: draft.generation,
            ordinal: draft.ordinal,
            train: draft.train,
            validation: validation_evidence
                .remove(&index)
                .unwrap_or(MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NotSelectedForValidation,
                }),
            equivalence: draft.equivalence,
            simplification: SimplifyDecl {
                rule: "none".into(),
                domain_preserved: true,
                nan_preserved: true,
                boundary_preserved: true,
            },
            direction: None,
            node_count: draft.tree.structural().unique_nodes() as u64,
        });
    }
    let mut recommendations = scores
        .iter()
        .filter(|candidate| {
            candidate.equivalence.disposition == MineEquivalenceDisposition::Distinct
        })
        .filter_map(|candidate| {
            candidate
                .validation
                .signed_score()
                .map(|score| (candidate.canonical_expression.clone(), score))
        })
        .collect::<Vec<_>>();
    recommendations.sort_by(|left, right| {
        right
            .1
            .abs()
            .total_cmp(&left.1.abs())
            .then_with(|| left.0.cmp(&right.0))
    });
    Ok(GpSearchResult {
        declaration,
        candidates: scores,
        recommendations,
        train_evaluations,
        validation_evaluations,
    })
}

pub fn run_external_search(
    request: &MineRunRequest,
    candidates: Vec<CandidateExpr>,
    train: &dyn CheckedFitnessEvaluator,
    validation: &dyn CheckedFitnessEvaluator,
) -> Result<ExternalSearchResult, MineError> {
    request.validate().map_err(|_| MineError::Internal)?;
    let registry = OperatorRegistry::platform();
    let mut drafts = Vec::new();
    drafts
        .try_reserve_exact(candidates.len())
        .map_err(|_| MineError::BudgetExceeded)?;
    for (ordinal, candidate) in candidates.into_iter().enumerate() {
        let tree = parse_checked_expression(&candidate.expression, &registry)
            .map_err(|_| MineError::Internal)?;
        let canonical = tree.canonical().to_string();
        let (score, measured_dates) = train.fitness_evidence(&tree)?;
        let train = if score.is_finite() && measured_dates > 0 {
            MineScoreEvidence::Measured {
                signed_mean_rank_ic: score,
                measured_dates: measured_dates as u64,
            }
        } else {
            MineScoreEvidence::Rejected {
                reason: if measured_dates == 0 {
                    MineScoreRejection::NoEligibleDates
                } else {
                    MineScoreRejection::NonFiniteDatedRankIc
                },
            }
        };
        drafts.push(CandidateDraft {
            candidate,
            tree,
            canonical: canonical.clone(),
            generation: 0,
            ordinal: ordinal as u64,
            train,
            equivalence: MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::Distinct,
                canonical_representative: canonical,
                numeric_representative: None,
                similarity: None,
            },
        });
    }
    let train_evaluations = drafts.len() as u64;
    if train_evaluations > request.budget {
        return Err(MineError::BudgetExceeded);
    }
    let remaining = (request.budget - train_evaluations) as usize;
    let population = 50usize.min((request.budget as usize) / 2);
    let (scores, recommendations, validation_evaluations) =
        finalize_drafts(drafts, train, validation, population.min(remaining))?;
    Ok(ExternalSearchResult {
        candidates: scores,
        recommendations,
        train_evaluations,
        validation_evaluations,
    })
}

fn finalize_drafts(
    mut drafts: Vec<CandidateDraft>,
    similarity: &dyn CheckedFitnessEvaluator,
    validation: &dyn CheckedFitnessEvaluator,
    validation_limit: usize,
) -> Result<FinalizedDrafts, MineError> {
    let mut canonical_representatives = HashMap::<String, usize>::new();
    let mut unique = Vec::new();
    for index in 0..drafts.len() {
        if let Some(representative) = canonical_representatives.get(&drafts[index].canonical) {
            drafts[index].equivalence = MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::CanonicalDuplicate,
                canonical_representative: drafts[*representative].canonical.clone(),
                numeric_representative: None,
                similarity: None,
            };
        } else {
            canonical_representatives.insert(drafts[index].canonical.clone(), index);
            unique.push(index);
        }
    }
    unique.sort_by(|left, right| drafts[*left].canonical.cmp(&drafts[*right].canonical));
    let mut numeric_representatives = Vec::<usize>::new();
    for index in unique {
        let mut equivalent = None;
        for representative in &numeric_representatives {
            if let Some(score) = similarity
                .numeric_similarity(&drafts[*representative].tree, &drafts[index].tree)?
                .filter(|score| score.abs() >= 0.95)
            {
                equivalent = Some((*representative, score));
                break;
            }
        }
        if let Some((representative, score)) = equivalent {
            drafts[index].equivalence = MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::NumericEquivalent,
                canonical_representative: drafts[index].canonical.clone(),
                numeric_representative: Some(drafts[representative].canonical.clone()),
                similarity: Some(score),
            };
        } else {
            numeric_representatives.push(index);
        }
    }
    let mut selected = numeric_representatives
        .into_iter()
        .filter_map(|index| {
            drafts[index]
                .train
                .signed_score()
                .map(|score| (index, score.abs()))
        })
        .collect::<Vec<_>>();
    selected.sort_by(|(left, left_score), (right, right_score)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| drafts[*left].canonical.cmp(&drafts[*right].canonical))
    });
    selected.truncate(validation_limit);
    let mut validation_evidence = HashMap::new();
    for &(index, _) in &selected {
        let (score, measured_dates) = validation.fitness_evidence(&drafts[index].tree)?;
        let evidence = if score.is_finite() && measured_dates > 0 {
            MineScoreEvidence::Measured {
                signed_mean_rank_ic: score,
                measured_dates: measured_dates as u64,
            }
        } else {
            MineScoreEvidence::Rejected {
                reason: if measured_dates == 0 {
                    MineScoreRejection::NoEligibleDates
                } else {
                    MineScoreRejection::NonFiniteDatedRankIc
                },
            }
        };
        validation_evidence.insert(index, evidence);
    }
    let validation_evaluations = selected.len() as u64;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(drafts.len())
        .map_err(|_| MineError::BudgetExceeded)?;
    for (index, draft) in drafts.into_iter().enumerate() {
        scores.push(MineCandidateScore {
            expression: draft.candidate.expression,
            canonical_expression: draft.canonical,
            provenance: draft.candidate.provenance,
            generation: draft.generation,
            ordinal: draft.ordinal,
            train: draft.train,
            validation: validation_evidence
                .remove(&index)
                .unwrap_or(MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NotSelectedForValidation,
                }),
            equivalence: draft.equivalence,
            simplification: SimplifyDecl {
                rule: "none".into(),
                domain_preserved: true,
                nan_preserved: true,
                boundary_preserved: true,
            },
            direction: None,
            node_count: draft.tree.structural().unique_nodes() as u64,
        });
    }
    let mut recommendations = scores
        .iter()
        .filter(|candidate| {
            candidate.equivalence.disposition == MineEquivalenceDisposition::Distinct
        })
        .filter_map(|candidate| {
            candidate
                .validation
                .signed_score()
                .map(|score| (candidate.canonical_expression.clone(), score))
        })
        .collect::<Vec<_>>();
    recommendations.sort_by(|left, right| {
        right
            .1
            .abs()
            .total_cmp(&left.1.abs())
            .then_with(|| left.0.cmp(&right.0))
    });
    Ok((scores, recommendations, validation_evaluations))
}

pub fn gp_execution_decl(
    request: &MineRunRequest,
    seed: u64,
) -> Result<MineGpExecutionDecl, MineError> {
    request.validate().map_err(|_| MineError::Internal)?;
    let budget = usize::try_from(request.budget).map_err(|_| MineError::BudgetExceeded)?;
    let population = 50usize.min(budget / 2);
    if population < 2 {
        return Err(MineError::BudgetExceeded);
    }
    let generations = ((budget - population) / population).max(1);
    Ok(MineGpExecutionDecl {
        algorithm: "alfars-gp-deterministic".into(),
        population_size: population as u64,
        max_generations: generations as u64,
        operators: request.operators.clone(),
        terminals: request.fields.clone(),
        max_depth: 6,
        tournament_size: 3,
        elitism: 2.min(population - 1) as u64,
        crossover_rate: 0.8,
        mutation_rate: 0.2,
        stall_generations: 5,
        seed,
    })
}

fn metadata_u64(candidate: &CandidateExpr, key: &str) -> Option<u64> {
    candidate
        .metadata
        .iter()
        .find(|(name, _)| name == key)
        .and_then(|(_, value)| value.parse().ok())
}

fn metadata_f64(candidate: &CandidateExpr, key: &str) -> Option<f64> {
    candidate
        .metadata
        .iter()
        .find(|(name, _)| name == key)
        .and_then(|(_, value)| value.parse().ok())
}
