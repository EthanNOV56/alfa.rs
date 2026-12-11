//! Deterministic GP and external-candidate search execution with a single
//! deduplicated `finalize_candidates` canonical + pairwise numeric clustering pass.

use std::collections::HashMap;

use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_expression};

use crate::error::MineError;
use crate::evaluator::CheckedFitnessEvaluator;
use crate::gp::{GpSource, GpSourceConfig, gp_execution_decl};
use crate::grammar::{CandidateExpr, MAX_MINE_EXPR_DEPTH, SimplifyDecl, validate_checked_grammar};
use crate::records::{
    MineCandidateScore, MineEquivalenceDisposition, MineEquivalenceEvidence, MineGpExecutionDecl,
    MineRunRequest, MineScoreEvidence, MineScoreRejection,
};

/// Output of deterministic GP search over train and validation evaluators.
#[derive(Debug, Clone, PartialEq)]
pub struct GpSearchResult {
    pub declaration: MineGpExecutionDecl,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

/// Output of external-candidate evaluation and equivalence filtering.
#[derive(Debug, Clone, PartialEq)]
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

type FinalizedCandidates = (Vec<MineCandidateScore>, Vec<(String, f64)>, u64);

/// Runs deterministic GP evolution (`GpSource`), deduplicates candidates via
/// canonical and `|corr| >= 0.95` numeric clustering, scores up to `population`
/// top train candidates on `validation`, and ranks recommendations.
pub fn run_gp_search(
    task_id: &str,
    request: &MineRunRequest,
    seed: u64,
    train: Box<dyn CheckedFitnessEvaluator>,
    validation: &dyn CheckedFitnessEvaluator,
) -> Result<GpSearchResult, MineError> {
    request.validate().map_err(|_| MineError::Internal)?;
    let declaration = gp_execution_decl(request, seed)?;
    let population =
        usize::try_from(declaration.population_size).map_err(|_| MineError::BudgetExceeded)?;
    let generations =
        usize::try_from(declaration.max_generations).map_err(|_| MineError::BudgetExceeded)?;
    let max_depth =
        usize::try_from(declaration.max_depth).map_err(|_| MineError::BudgetExceeded)?;
    let tournament_size =
        usize::try_from(declaration.tournament_size).map_err(|_| MineError::BudgetExceeded)?;
    let elitism = usize::try_from(declaration.elitism).map_err(|_| MineError::BudgetExceeded)?;
    let stall_generations =
        usize::try_from(declaration.stall_generations).map_err(|_| MineError::BudgetExceeded)?;
    let estimated_bytes = declaration
        .population_size
        .checked_mul(declaration.max_generations)
        .and_then(|evaluations| evaluations.checked_mul(4096))
        .and_then(|bytes| bytes.checked_add(declaration.population_size.checked_mul(8192)?))
        .ok_or(MineError::BudgetExceeded)?;
    if estimated_bytes > request.max_task_allocation_bytes {
        return Err(MineError::BudgetExceeded);
    }
    let config = GpSourceConfig {
        population_size: population,
        max_generations: generations,
        operators: declaration.operators.clone(),
        terminals: declaration.terminals.clone(),
        max_depth,
        tournament_size,
        elitism,
        crossover_rate: declaration.crossover_rate,
        mutation_rate: declaration.mutation_rate,
        stall_generations,
    };
    let mut source = GpSource::new(task_id.to_string(), config, seed, train)?;
    let registry = OperatorRegistry::platform();
    let mut drafts = Vec::new();
    drafts
        .try_reserve_exact(population.saturating_mul(generations))
        .map_err(|_| MineError::BudgetExceeded)?;
    let mut ordinal = 0u64;
    for generation_index in 0..generations {
        let batch = source.next_generation()?;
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
            let train_score = match score {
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
                train: train_score,
                equivalence: MineEquivalenceEvidence {
                    disposition: MineEquivalenceDisposition::Distinct,
                    canonical_representative: canonical,
                    numeric_representative: None,
                    similarity: None,
                },
            });
            ordinal = ordinal.checked_add(1).ok_or(MineError::BudgetExceeded)?;
        }
        if generation_index == 0 && !batch_has_measured {
            break;
        }
    }

    let train_evaluations = u64::try_from(drafts.len()).map_err(|_| MineError::BudgetExceeded)?;
    let (candidates, recommendations, validation_evaluations) =
        finalize_candidates(drafts, source.evaluator(), validation, population)?;
    Ok(GpSearchResult {
        declaration,
        candidates,
        recommendations,
        train_evaluations,
        validation_evaluations,
    })
}

/// Evaluates externally supplied candidates against `train`, gates every expression
/// through `grammar::validate_checked_grammar`, deduplicates via the shared
/// `finalize_candidates` pass, and scores up to `min(50, budget/2, budget - train_evaluations)`
/// distinct candidates on `validation`.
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
        validate_checked_grammar(
            &tree,
            &request.operators,
            &request.fields,
            Some(MAX_MINE_EXPR_DEPTH),
        )
        .map_err(|_| MineError::Internal)?;
        let canonical = tree.canonical().to_string();
        let (score, measured_dates) = train.fitness_evidence(&tree)?;
        let train_score = score_evidence(score, measured_dates)?;
        let ordinal_u64 = u64::try_from(ordinal).map_err(|_| MineError::BudgetExceeded)?;
        drafts.push(CandidateDraft {
            candidate,
            tree,
            canonical: canonical.clone(),
            generation: 0,
            ordinal: ordinal_u64,
            train: train_score,
            equivalence: MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::Distinct,
                canonical_representative: canonical,
                numeric_representative: None,
                similarity: None,
            },
        });
    }
    let train_evaluations = u64::try_from(drafts.len()).map_err(|_| MineError::BudgetExceeded)?;
    if train_evaluations > request.budget {
        return Err(MineError::BudgetExceeded);
    }
    let remaining = usize::try_from(request.budget - train_evaluations)
        .map_err(|_| MineError::BudgetExceeded)?;
    let budget_usize = usize::try_from(request.budget).map_err(|_| MineError::BudgetExceeded)?;
    let population = 50usize.min(budget_usize / 2);
    let (scores, recommendations, validation_evaluations) =
        finalize_candidates(drafts, train, validation, population.min(remaining))?;
    Ok(ExternalSearchResult {
        candidates: scores,
        recommendations,
        train_evaluations,
        validation_evaluations,
    })
}

fn score_evidence(score: f64, measured_dates: usize) -> Result<MineScoreEvidence, MineError> {
    if score.is_finite() && measured_dates > 0 {
        let dates = u64::try_from(measured_dates).map_err(|_| MineError::BudgetExceeded)?;
        Ok(MineScoreEvidence::Measured {
            signed_mean_rank_ic: score,
            measured_dates: dates,
        })
    } else {
        Ok(MineScoreEvidence::Rejected {
            reason: if measured_dates == 0 {
                MineScoreRejection::NoEligibleDates
            } else {
                MineScoreRejection::NonFiniteDatedRankIc
            },
        })
    }
}

fn finalize_candidates(
    mut drafts: Vec<CandidateDraft>,
    similarity: &dyn CheckedFitnessEvaluator,
    validation: &dyn CheckedFitnessEvaluator,
    validation_limit: usize,
) -> Result<FinalizedCandidates, MineError> {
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
        validation_evidence.insert(index, score_evidence(score, measured_dates)?);
    }
    let validation_evaluations =
        u64::try_from(selected.len()).map_err(|_| MineError::BudgetExceeded)?;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(drafts.len())
        .map_err(|_| MineError::BudgetExceeded)?;
    for (index, draft) in drafts.into_iter().enumerate() {
        let node_count = u64::try_from(draft.tree.structural().unique_nodes())
            .map_err(|_| MineError::BudgetExceeded)?;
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
            node_count,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{SourceKind, SourceProvenance};
    use crate::records::MineRunSourceDecl;
    use alfars_core::time::{Date, DateRange, Timestamp};

    struct TrivialEvaluator;

    impl CheckedFitnessEvaluator for TrivialEvaluator {
        fn fitness(&self, _expr: &CheckedExpr) -> Result<f64, MineError> {
            Ok(1.0)
        }

        fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
            Ok(vec![1.0; exprs.len()])
        }
    }

    static EVAL: TrivialEvaluator = TrivialEvaluator;

    fn provenance(kind: SourceKind, request_id: &str) -> SourceProvenance {
        SourceProvenance {
            source: kind,
            request_id: request_id.to_string(),
            model_version: None,
            prompt_hash: None,
            at: Timestamp(0),
        }
    }

    fn runtime_anchor_request() -> MineRunRequest {
        MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2],
            operators: vec!["add".into(), "sub".into()],
            fields: vec!["close".into(), "volume".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
            validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 1 << 20,
            source: MineRunSourceDecl::Gp,
        }
    }

    #[test]
    fn lab_mine_gp_and_external_representative_shortlist_exact() {
        let mut request = runtime_anchor_request();
        request.budget = 6;
        let candidates = vec![
            CandidateExpr {
                expression: "1d:close + 1d:volume".into(),
                provenance: provenance(SourceKind::ExternalModel, "response-1"),
                metadata: Vec::new(),
            },
            CandidateExpr {
                expression: "1d:close + 1d:volume".into(),
                provenance: provenance(SourceKind::ExternalModel, "response-1"),
                metadata: Vec::new(),
            },
            CandidateExpr {
                expression: "1d:close - 1d:volume".into(),
                provenance: provenance(SourceKind::ExternalModel, "response-1"),
                metadata: Vec::new(),
            },
            CandidateExpr {
                expression: "1d:close + 1d:volume".into(),
                provenance: provenance(SourceKind::ExternalModel, "response-1"),
                metadata: Vec::new(),
            },
            CandidateExpr {
                expression: "1d:close - 1d:volume".into(),
                provenance: provenance(SourceKind::ExternalModel, "response-1"),
                metadata: Vec::new(),
            },
        ];
        let result = run_external_search(&request, candidates, &EVAL, &EVAL).unwrap();
        assert_eq!(result.train_evaluations, 5);
        assert_eq!(result.validation_evaluations, 1);
        assert_eq!(result.recommendations.len(), 1);
        assert_eq!(
            result
                .candidates
                .iter()
                .filter(|row| {
                    row.equivalence.disposition == MineEquivalenceDisposition::CanonicalDuplicate
                        && matches!(
                            row.validation,
                            MineScoreEvidence::Rejected {
                                reason: MineScoreRejection::NotSelectedForValidation
                            }
                        )
                })
                .count(),
            3
        );
    }

    #[test]
    fn run_external_search_enforces_checked_grammar_gate() {
        let request = runtime_anchor_request();
        let disallowed = CandidateExpr {
            expression: "1d:close * 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-bad-op"),
            metadata: Vec::new(),
        };
        assert_eq!(
            run_external_search(&request, vec![disallowed], &EVAL, &EVAL),
            Err(MineError::Internal)
        );
    }

    #[test]
    fn mine_run_gp_execution_decl_identity_complete() {
        let request = runtime_anchor_request();
        let result = run_gp_search(
            "mine-anchor",
            &request,
            42,
            Box::new(TrivialEvaluator),
            &EVAL,
        )
        .unwrap();
        assert_eq!(result.declaration.algorithm, "alfars-gp-deterministic");
        assert_eq!(result.declaration.seed, 42);
        assert_eq!(result.declaration.operators, request.operators);
        assert_eq!(result.declaration.terminals, request.fields);
    }

    #[test]
    fn mine_run_total_evaluation_budget_exact() {
        let request = runtime_anchor_request();
        let result = run_gp_search(
            "mine-budget",
            &request,
            7,
            Box::new(TrivialEvaluator),
            &EVAL,
        )
        .unwrap();
        assert!(result.train_evaluations + result.validation_evaluations <= request.budget);
    }

    #[test]
    fn mine_run_gp_narrow_grammar_population_terminates() {
        let mut request = runtime_anchor_request();
        request.operators = vec!["neg".into()];
        request.fields = vec!["close".into()];
        request.budget = 20;
        let result = run_gp_search(
            "mine-narrow-grammar",
            &request,
            17,
            Box::new(TrivialEvaluator),
            &EVAL,
        )
        .unwrap();
        assert_eq!(result.declaration.population_size, 10);
        assert_eq!(result.train_evaluations, 10);
        assert!(result.candidates.len() >= 6);
        assert!(result.candidates.iter().any(
            |row| row.equivalence.disposition == MineEquivalenceDisposition::CanonicalDuplicate
        ));
    }

    #[test]
    fn mine_run_gp_first_generation_no_eligible_dates_stops() {
        struct NoDates;
        impl CheckedFitnessEvaluator for NoDates {
            fn fitness(&self, _expr: &CheckedExpr) -> Result<f64, MineError> {
                Ok(f64::NAN)
            }
            fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
                Ok(vec![f64::NAN; exprs.len()])
            }
            fn fitness_evidence(&self, _expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
                Ok((f64::NAN, 0))
            }
        }
        struct ValidationMustNotRun(std::sync::atomic::AtomicUsize);
        impl CheckedFitnessEvaluator for ValidationMustNotRun {
            fn fitness(&self, _expr: &CheckedExpr) -> Result<f64, MineError> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(MineError::Internal)
            }
            fn fitness_batch(&self, _exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(MineError::Internal)
            }
        }
        let mut request = runtime_anchor_request();
        request.budget = 150;
        request.max_task_allocation_bytes = 32 << 20;
        let validation = ValidationMustNotRun(std::sync::atomic::AtomicUsize::new(0));
        let result = run_gp_search(
            "mine-no-eligible-generation-zero",
            &request,
            23,
            Box::new(NoDates),
            &validation,
        )
        .unwrap();
        assert_eq!(validation.0.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(result.declaration.max_generations, 2);
        assert_eq!(result.train_evaluations, 50);
        assert_eq!(result.validation_evaluations, 0);
        assert!(result.recommendations.is_empty());
        assert!(result.candidates.iter().all(|row| {
            matches!(
                row.train,
                MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NoEligibleDates
                }
            ) && matches!(
                row.validation,
                MineScoreEvidence::Rejected {
                    reason: MineScoreRejection::NotSelectedForValidation
                }
            )
        }));
    }

    #[test]
    fn mine_run_score_rejection_typed() {
        struct NoDates;
        impl CheckedFitnessEvaluator for NoDates {
            fn fitness(&self, _expr: &CheckedExpr) -> Result<f64, MineError> {
                Ok(f64::NAN)
            }
            fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
                Ok(vec![f64::NAN; exprs.len()])
            }
            fn fitness_evidence(&self, _expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
                Ok((f64::NAN, 0))
            }
        }
        let request = runtime_anchor_request();
        let candidate = CandidateExpr {
            expression: "1d:close + 1d:volume".into(),
            provenance: provenance(SourceKind::Gp, "typed-rejection"),
            metadata: Vec::new(),
        };
        let result = run_external_search(&request, vec![candidate], &NoDates, &NoDates).unwrap();
        assert!(matches!(
            result.candidates[0].train,
            MineScoreEvidence::Rejected {
                reason: MineScoreRejection::NoEligibleDates
            }
        ));
    }

    #[test]
    fn mine_run_gp_deterministic_rerun() {
        let request = runtime_anchor_request();
        let left = run_gp_search(
            "mine-repeat",
            &request,
            99,
            Box::new(TrivialEvaluator),
            &EVAL,
        )
        .unwrap();
        let right = run_gp_search(
            "mine-repeat",
            &request,
            99,
            Box::new(TrivialEvaluator),
            &EVAL,
        )
        .unwrap();
        assert_eq!(left.declaration, right.declaration);
        assert_eq!(left.candidates, right.candidates);
        assert_eq!(left.recommendations, right.recommendations);
        assert!(
            left.candidates
                .iter()
                .all(|candidate| candidate.direction.is_none())
        );
    }
}
