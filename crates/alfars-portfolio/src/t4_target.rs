//! L2 multi-sleeve T4 portfolio construction and long-only weight projection algorithms
//! re-homed out of L0 `alfars-contracts::legacy::portfolio_t4_dto` (ADR-007 Stage 1d).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

use std::collections::BTreeSet;

use alfars_contracts::legacy::portfolio_t4_dto::{
    PortfolioDateBinding, PortfolioError, PortfolioRunRequest, PortfolioTargetInputs,
    PortfolioTargetSnapshot, ResolvedPortfolioBook,
};
use alfars_core::time::MarketTz;
use sha2::{Digest, Sha256};

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}

fn fixed_order_sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |sum, value| sum + value)
}

fn portfolio_producer_code_hash() -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.portfolio.producer\0");
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(alfars_core::provenance::git_hash().as_bytes());
    format!("{:x}", hash.finalize())
}

pub fn project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, PortfolioError> {
    const TOLERANCE: f64 = 1e-12;
    let mut effective = Vec::new();
    effective
        .try_reserve_exact(original.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "effective long-only weight allocation failed".into(),
        })?;
    let mut projected_negative_mass = 0.0_f64;
    for &weight in original {
        if !weight.is_finite() || weight < -TOLERANCE {
            return Err(invalid(format!(
                "long-only weight lies outside the fixed numerical-zero bridge: weight={weight:.17e}"
            )));
        }
        if weight <= 0.0 {
            if weight < 0.0 {
                projected_negative_mass += -weight;
                if !projected_negative_mass.is_finite() || projected_negative_mass > TOLERANCE {
                    return Err(invalid(format!(
                        "aggregate projected negative mass exceeds the fixed numerical-zero bridge: mass={projected_negative_mass:.17e}"
                    )));
                }
            }
            effective.push(0.0);
        } else {
            effective.push(weight);
        }
    }
    let effective_sum = fixed_order_sum(&effective);
    if !effective_sum.is_finite() || (effective_sum - 1.0).abs() > TOLERANCE {
        return Err(invalid(format!(
            "effective long-only weights are not fully invested: sum={effective_sum:.17e}"
        )));
    }
    Ok(effective)
}

pub fn build_portfolio_target(
    request: &PortfolioRunRequest,
    sleeve_books: &[Vec<ResolvedPortfolioBook>],
) -> Result<PortfolioTargetSnapshot, PortfolioError> {
    let sleeves = request.sleeves();
    if sleeve_books.len() != sleeves.len() {
        return Err(PortfolioError::SourceMismatch {
            detail: "resolved sleeve count differs from the immutable request".into(),
        });
    }
    let allocation_weights = request.allocation().resolved(sleeves.len())?;
    let mut input_bindings = Vec::new();
    input_bindings
        .try_reserve_exact(
            sleeve_books
                .iter()
                .try_fold(0usize, |sum, books| sum.checked_add(books.len()))
                .ok_or_else(|| invalid("resolved input binding count overflows usize"))?,
        )
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio input bindings".into(),
        })?;
    let mut output_dates = BTreeSet::new();
    let mut union_instruments = BTreeSet::new();
    let mut common_first = None;
    let mut common_source: Option<(u64, String, String, String, String, String, String)> = None;

    for (sleeve_ordinal, (declared, books)) in sleeves.iter().zip(sleeve_books).enumerate() {
        let sleeve_ordinal_u32 = u32::try_from(sleeve_ordinal)
            .map_err(|_| invalid("sleeve ordinal exceeds u32 range"))?;
        if books.len() != declared.ordered_opt_runs().len() || books.is_empty() {
            return Err(PortfolioError::SourceMismatch {
                detail: format!(
                    "resolved Book roster differs for sleeve {}",
                    declared.name()
                ),
            });
        }
        if !books
            .windows(2)
            .all(|pair| pair[0].binding.rebalance_at() < pair[1].binding.rebalance_at())
        {
            return Err(PortfolioError::SourceMismatch {
                detail: format!(
                    "rebalance instants are not strictly increasing for sleeve {}",
                    declared.name()
                ),
            });
        }
        let first = books[0].binding.rebalance_at();
        if common_first
            .replace(first)
            .is_some_and(|expected| expected != first)
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "all sleeves must have the same first rebalance instant".into(),
            });
        }
        for (book_ordinal, (expected_id, book)) in
            declared.ordered_opt_runs().iter().zip(books).enumerate()
        {
            let book_ordinal_u32 = u32::try_from(book_ordinal)
                .map_err(|_| invalid("book ordinal exceeds u32 range"))?;
            if book.binding.opt_run_id() != expected_id
                || book.binding.sleeve_ordinal() != sleeve_ordinal_u32
                || book.binding.sleeve_book_ordinal() != book_ordinal_u32
                || book.binding.sleeve_name() != declared.name()
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "resolved Book binding does not match request order".into(),
                });
            }
            book.binding.deterministic_fingerprint()?;
            let source_identity = (
                book.binding.research_cutoff_micros(),
                book.binding.research_scope_id().to_owned(),
                book.binding.market().to_owned(),
                book.binding.calendar_fingerprint().to_owned(),
                book.binding.return_dataset_name().to_owned(),
                book.binding.source_name().to_owned(),
                book.binding.source_configuration_fingerprint().to_owned(),
            );
            if source_identity.0 != request.research_cutoff().micros()
                || source_identity.2 != "CN"
                || source_identity.4 != request.data().market_dataset()
            {
                return Err(PortfolioError::SourceMismatch {
                    detail:
                        "committed Book cutoff/market/daily dataset differs from the Portfolio request"
                            .into(),
                });
            }
            if let Some(expected) = &common_source {
                if expected != &source_identity {
                    return Err(PortfolioError::SourceMismatch {
                        detail:
                            "committed Books do not share one cutoff/scope/market/calendar/daily-source identity"
                                .into(),
                    });
                }
            } else {
                common_source = Some(source_identity);
            }
            if book.instruments.len() != book.weights.len()
                || book.instruments.is_empty()
                || !book.instruments.windows(2).all(|pair| pair[0] < pair[1])
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "resolved Book axis is empty, unsorted, duplicated, or misaligned"
                        .into(),
                });
            }
            let effective = project_long_only_weights(&book.weights)?;
            if effective != book.weights {
                return Err(PortfolioError::SourceMismatch {
                    detail:
                        "resolved Book weights were not projected through the shared numerical bridge"
                            .into(),
                });
            }
            let date = book
                .binding
                .rebalance_at()
                .date_in(MarketTz::Utc)
                .map_err(|e| invalid(e.to_string()))?;
            if date >= request.window().start() && date <= request.window().end() {
                output_dates.insert(book.binding.rebalance_at());
            }
            union_instruments.extend(book.instruments.iter().copied());
            input_bindings.push(book.binding.clone());
        }
    }

    let dates = output_dates.into_iter().collect::<Vec<_>>();
    let instruments = union_instruments.into_iter().collect::<Vec<_>>();
    if dates.is_empty() || dates.len() > request.max_rebalance_dates() {
        return Err(invalid(
            "Portfolio target date count is empty or exceeds its cap",
        ));
    }
    if instruments.is_empty() || instruments.len() > request.max_assets() {
        return Err(invalid("Portfolio target axis is empty or exceeds its cap"));
    }
    let cell_count = dates
        .len()
        .checked_mul(instruments.len())
        .filter(|cells| *cells <= request.max_target_cells())
        .ok_or_else(|| invalid("Portfolio target cell count exceeds its cap"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(cell_count)
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio target cells".into(),
        })?;
    weights.resize(cell_count, 0.0);
    let mut date_bindings = Vec::new();
    date_bindings
        .try_reserve_exact(dates.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio date bindings".into(),
        })?;
    let mut cursors = vec![0usize; sleeve_books.len()];
    for (date_ordinal, at) in dates.iter().copied().enumerate() {
        let mut active_opt_runs = Vec::new();
        active_opt_runs
            .try_reserve_exact(sleeve_books.len())
            .map_err(|_| PortfolioError::ResourceLimit {
                detail: "unable to reserve active OptRun roster".into(),
            })?;
        let row =
            &mut weights[date_ordinal * instruments.len()..(date_ordinal + 1) * instruments.len()];
        for (sleeve_ordinal, books) in sleeve_books.iter().enumerate() {
            while cursors[sleeve_ordinal] + 1 < books.len()
                && books[cursors[sleeve_ordinal] + 1].binding.rebalance_at() <= at
            {
                cursors[sleeve_ordinal] += 1;
            }
            let active = &books[cursors[sleeve_ordinal]];
            if active.binding.rebalance_at() > at {
                return Err(PortfolioError::SourceMismatch {
                    detail: "a target date has no active Book in every sleeve".into(),
                });
            }
            active_opt_runs.push(active.binding.opt_run_id().clone());
            for (&instrument, &source_weight) in active.instruments.iter().zip(&active.weights) {
                let target_index = instruments.binary_search(&instrument).map_err(|_| {
                    PortfolioError::Internal {
                        reason: "union axis missing source instrument".into(),
                    }
                })?;
                row[target_index] += allocation_weights[sleeve_ordinal] * source_weight;
            }
        }
        if row
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
            || (fixed_order_sum(row) - 1.0).abs() > 1e-12
        {
            return Err(invalid(
                "constructed Portfolio target row is not long-only and fully invested",
            ));
        }
        let binding = PortfolioDateBinding::new(at, active_opt_runs);
        binding.deterministic_fingerprint()?;
        date_bindings.push(binding);
    }

    let request_fingerprint = request.deterministic_fingerprint()?;
    let producer_code_hash = portfolio_producer_code_hash();
    PortfolioTargetSnapshot::new(PortfolioTargetInputs {
        request_fingerprint,
        allocation_weights,
        input_bindings,
        date_bindings,
        dates,
        instruments,
        weights,
        producer_code_hash,
    })
}

#[cfg(test)]
mod tests {
    use alfars_contracts::domain_ids::opt::OptRunId;
    use alfars_contracts::legacy::exec_decls::{
        AuctionDecl, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy,
        ExecutionBenchmark, LimitMoveDecl, MatchMode, MatchingDecl,
        MatchingLocalTimeOfDay as LocalTimeOfDay, OrderExecutionModel, ParticipationDecl,
        QueueingDecl, ReopeningDecl, SessionDecl, SizingPolicy, TriggerSemanticsDecl,
        ZeroSharePolicy,
    };
    use alfars_contracts::legacy::portfolio_t4_dto::{
        PortfolioAllocationDecl, PortfolioBookBinding, PortfolioBookBindingInit,
        PortfolioBookReconstructionDecl, PortfolioCostDecl, PortfolioMarkPolicy,
        PortfolioMarketDataDecl, PortfolioReconstructionSegmentDecl, PortfolioRunLimits,
        PortfolioRunRequest, PortfolioSizingSourceDecl, PortfolioSleeveInput, PortfolioT4Decl,
        ResolvedPortfolioBook,
    };
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{Date, DateRange, Timestamp};

    use super::{build_portfolio_target, project_long_only_weights};

    fn hash(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    fn at(date: Date) -> Timestamp {
        Timestamp::from_micros(u64::from(date.days()) * 86_400_000_000 + 34_200_000_000)
    }

    fn matching() -> MatchingDecl {
        MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Exclude,
            reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
            zero_share_policy: ZeroSharePolicy::RoundToBoardLot,
            trigger_semantics: TriggerSemanticsDecl {
                trigger_separate_from_fill: true,
            },
            deadline_policy: DeadlinePolicy::Carry,
            queueing: QueueingDecl::Fifo,
            cross_book: CrossBookDecl::SelfCrossGuard,
            bar_path: BarPathDecl::BarClose,
            block_basket: BlockBasketDecl::Exclude,
            sessions: SessionDecl {
                market: "CN".into(),
                continuous: vec![
                    (
                        LocalTimeOfDay::from_hms(9, 30, 0),
                        LocalTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        LocalTimeOfDay::from_hms(13, 0, 0),
                        LocalTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        }
    }

    fn request(
        sleeves: Vec<PortfolioSleeveInput>,
        allocation: PortfolioAllocationDecl,
        start: Date,
        end: Date,
    ) -> PortfolioRunRequest {
        PortfolioRunRequest::new(
            sleeves,
            allocation,
            DateRange::new(start, end).unwrap(),
            Timestamp::from_micros((u64::from(end.days()) + 1) * 86_400_000_000 - 1),
            PortfolioMarketDataDecl::new(
                "cn-daily".into(),
                "cn-tick".into(),
                "cn-rules".into(),
                vec![
                    PortfolioReconstructionSegmentDecl::new(
                        DateRange::new(start, end).unwrap(),
                        PortfolioBookReconstructionDecl::DepthSnapshot10,
                    )
                    .unwrap(),
                ],
            )
            .unwrap(),
            PortfolioT4Decl::historical_cn_v1(
                matching(),
                OrderExecutionModel {
                    benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                    sizing: SizingPolicy::FixedAtDecision,
                },
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.0005).unwrap(),
                1_000_000.0,
            )
            .unwrap(),
            PortfolioRunLimits {
                max_sleeves: 4,
                max_input_books: 16,
                max_rebalance_dates: 16,
                max_assets: 16,
                max_target_cells: 256,
                max_reconstruction_segments: 4,
                max_market_events: 10_000,
                max_event_chunks: 100,
                max_events_per_chunk: 100,
                max_book_levels: 100,
                max_reconciliation_snapshots: 100,
                max_mark_sessions: 16,
                max_mark_cells: 256,
                max_release_schedule_cells: 160_000,
                max_orders: 10_000,
                max_fills: 10_000,
                max_dependency_edges: 1_000,
                max_artifact_bytes: 1_000_000,
                max_task_allocation_bytes: 16_000_000,
            },
        )
        .unwrap()
    }

    fn binding(
        sleeve: u32,
        name: &str,
        book: u32,
        run: &OptRunId,
        rebalance_at: Timestamp,
        research_cutoff: Timestamp,
    ) -> PortfolioBookBinding {
        PortfolioBookBinding::from_committed(PortfolioBookBindingInit {
            sleeve_ordinal: sleeve,
            sleeve_name: name.into(),
            sleeve_book_ordinal: book,
            opt_run_id: run.clone(),
            rebalance_at,
            book_id: hash(20 + sleeve as u8),
            weight_artifact_id: hash(30 + book as u8),
            strat_run_id: hash(40 + sleeve as u8),
            opt_source_commitment: hash(50 + book as u8),
            research_cutoff_micros: research_cutoff.micros(),
            research_scope_id: hash(60),
            market: "CN".into(),
            calendar_fingerprint: hash(61),
            return_dataset_name: "cn-daily".into(),
            source_name: "tushare".into(),
            source_configuration_fingerprint: hash(62),
        })
    }

    #[test]
    fn project_long_only_weights_enforces_numerical_zero_bridge() {
        let clamped = project_long_only_weights(&[-1e-13, 0.4, 0.6]).unwrap();
        assert_eq!(clamped, vec![0.0, 0.4, 0.6]);

        assert!(project_long_only_weights(&[-1e-9, 0.4, 0.6]).is_err());
        assert!(project_long_only_weights(&[0.4, 0.5]).is_err());
        assert!(project_long_only_weights(&[f64::NAN, 1.0]).is_err());
    }

    #[test]
    fn portfolio_t4_target_equal_fixed_owner_exact() {
        let d1 = Date::from_civil(2025, 1, 2).unwrap();
        let d2 = Date::from_civil(2025, 1, 3).unwrap();
        let d3 = Date::from_civil(2025, 1, 6).unwrap();
        let a1 = OptRunId::parse(&hash(1)).unwrap();
        let a2 = OptRunId::parse(&hash(2)).unwrap();
        let b1 = OptRunId::parse(&hash(3)).unwrap();
        let b2 = OptRunId::parse(&hash(4)).unwrap();
        let declared = vec![
            PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
            PortfolioSleeveInput::new("beta".into(), vec![b1.clone(), b2.clone()]).unwrap(),
        ];
        let fixed_request = request(
            declared,
            PortfolioAllocationDecl::Fixed {
                weights: vec![0.25, 0.75],
            },
            d1,
            d3,
        );
        let cutoff = fixed_request.research_cutoff();
        let books = vec![
            vec![
                ResolvedPortfolioBook {
                    binding: binding(0, "alpha", 0, &a1, at(d1), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
                    weights: vec![0.6, 0.4],
                },
                ResolvedPortfolioBook {
                    binding: binding(0, "alpha", 1, &a2, at(d2), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
                    weights: vec![0.2, 0.8],
                },
            ],
            vec![
                ResolvedPortfolioBook {
                    binding: binding(1, "beta", 0, &b1, at(d1), cutoff),
                    instruments: vec![InstrumentId::new(2), InstrumentId::new(3)],
                    weights: vec![0.5, 0.5],
                },
                ResolvedPortfolioBook {
                    binding: binding(1, "beta", 1, &b2, at(d3), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(3)],
                    weights: vec![0.5, 0.5],
                },
            ],
        ];
        let target = build_portfolio_target(&fixed_request, &books).unwrap();
        target.validate_owner().unwrap();
        assert_eq!(target.dates(), &[at(d1), at(d2), at(d3)]);
        assert_eq!(
            target.instruments(),
            &[
                InstrumentId::new(1),
                InstrumentId::new(2),
                InstrumentId::new(3)
            ]
        );
        assert_eq!(
            target.weights(),
            &[0.15, 0.475, 0.375, 0.05, 0.575, 0.375, 0.425, 0.2, 0.375]
        );
        assert_eq!(
            target.active_opt_runs(1).unwrap(),
            &[a2.clone(), b1.clone()]
        );
        assert_eq!(
            target.active_opt_runs(2).unwrap(),
            &[a2.clone(), b2.clone()]
        );
        assert_eq!(target.id().as_str(), target.deterministic_fingerprint());

        let equal_request = request(
            vec![
                PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
                PortfolioSleeveInput::new("beta".into(), vec![b1.clone(), b2.clone()]).unwrap(),
            ],
            PortfolioAllocationDecl::Equal,
            d1,
            d3,
        );
        let equal_target = build_portfolio_target(&equal_request, &books).unwrap();
        assert_eq!(&equal_target.weights()[..3], &[0.3, 0.45, 0.25]);

        let one_sleeve_request = request(
            vec![PortfolioSleeveInput::new("alpha".into(), vec![a1, a2]).unwrap()],
            PortfolioAllocationDecl::Equal,
            d1,
            d3,
        );
        let one_sleeve_target =
            build_portfolio_target(&one_sleeve_request, &[books[0].clone()]).unwrap();
        assert_eq!(one_sleeve_target.input_binding_count(), 2);
        assert_eq!(&one_sleeve_target.weights()[..2], &[0.6, 0.4]);
    }
}
