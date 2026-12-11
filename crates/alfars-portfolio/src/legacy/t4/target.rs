//! Quarantined CN T4 target envelope construction delegating all temporal alignment,
//! multi-sleeve blending, and long-only simplex projection one-way to core `crate::blend`.

use std::io::Write;

use alfars_contracts::legacy::portfolio_t4_dto::{
    PortfolioAllocationDecl, PortfolioDateBinding, PortfolioRunRequest, PortfolioTargetInputs,
    PortfolioTargetSnapshot,
};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::MarketTz;

use crate::blend::{
    BlendedPortfolioTarget, LONG_ONLY_ZERO_TOL, SleeveAllocation, SleeveBlendConfig,
    SleeveBookSlice, blend_sleeves,
};
use crate::error::PortfolioError;

use super::{ResolvedPortfolioBook, T4PortfolioError};

fn invalid(detail: impl Into<String>) -> T4PortfolioError {
    T4PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}

fn write_hash_bytes(sink: &mut Sha256Sink, bytes: &[u8]) -> Result<(), T4PortfolioError> {
    sink.write_all(bytes)
        .map_err(|error| T4PortfolioError::Internal {
            reason: format!("Portfolio target SHA-256 stream error: {error}"),
        })
}

fn portfolio_producer_code_hash() -> Result<String, T4PortfolioError> {
    let mut sink = Sha256Sink::new();
    write_hash_bytes(&mut sink, b"alfars.portfolio.producer\0")?;
    write_hash_bytes(&mut sink, env!("CARGO_PKG_VERSION").as_bytes())?;
    write_hash_bytes(&mut sink, alfars_core::provenance::git_hash().as_bytes())?;
    Ok(Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner())
}

/// T4 compatibility wrapper delegating numerical-zero long-only projection to [`crate::blend`].
pub fn project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, T4PortfolioError> {
    crate::blend::project_long_only_weights(original).map_err(T4PortfolioError::from)
}

/// Validate CN T4 committed book provenance and construct a [`PortfolioTargetSnapshot`]
/// by delegating all alignment, carry-forward cursor traversal, and weighted blending
/// directly to [`crate::blend::blend_sleeves`].
pub fn build_portfolio_target(
    request: &PortfolioRunRequest,
    sleeve_books: &[Vec<ResolvedPortfolioBook>],
) -> Result<PortfolioTargetSnapshot, T4PortfolioError> {
    let sleeves = request.sleeves();
    if sleeve_books.len() != sleeves.len() {
        return Err(T4PortfolioError::SourceMismatch {
            detail: "resolved sleeve count differs from the immutable request".into(),
        });
    }
    let _validated_allocation = request.allocation().resolved(sleeves.len())?;

    let mut input_bindings = Vec::new();
    input_bindings
        .try_reserve_exact(
            sleeve_books
                .iter()
                .try_fold(0usize, |sum, books| sum.checked_add(books.len()))
                .ok_or_else(|| invalid("resolved input binding count overflows usize"))?,
        )
        .map_err(|_| T4PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio input bindings".into(),
        })?;

    let mut sleeve_slices_storage: Vec<Vec<SleeveBookSlice<'_>>> = Vec::new();
    sleeve_slices_storage
        .try_reserve_exact(sleeve_books.len())
        .map_err(|_| T4PortfolioError::ResourceLimit {
            detail: "unable to reserve sleeve book slice storage".into(),
        })?;

    let mut common_source: Option<(u64, String, String, String, String, String, String)> = None;

    for (sleeve_ordinal, (declared, books)) in sleeves.iter().zip(sleeve_books).enumerate() {
        let sleeve_ordinal_u32 = u32::try_from(sleeve_ordinal)
            .map_err(|_| invalid("sleeve ordinal exceeds u32 range"))?;
        if books.len() != declared.ordered_opt_runs().len() || books.is_empty() {
            return Err(T4PortfolioError::SourceMismatch {
                detail: format!(
                    "resolved Book roster differs for sleeve {}",
                    declared.name()
                ),
            });
        }

        let mut slices = Vec::new();
        slices
            .try_reserve_exact(books.len())
            .map_err(|_| T4PortfolioError::ResourceLimit {
                detail: "unable to reserve sleeve book slices".into(),
            })?;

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
                return Err(T4PortfolioError::SourceMismatch {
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
                return Err(T4PortfolioError::SourceMismatch {
                    detail:
                        "committed Book cutoff/market/daily dataset differs from the Portfolio request"
                            .into(),
                });
            }
            if let Some(expected) = &common_source {
                if expected != &source_identity {
                    return Err(T4PortfolioError::SourceMismatch {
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
                return Err(T4PortfolioError::SourceMismatch {
                    detail: "resolved Book axis is empty, unsorted, duplicated, or misaligned"
                        .into(),
                });
            }
            let effective = project_long_only_weights(&book.weights)?;
            if effective != book.weights {
                return Err(T4PortfolioError::SourceMismatch {
                    detail: format!(
                        "resolved Book weights were not projected through the shared numerical bridge (tol={LONG_ONLY_ZERO_TOL:.0e})"
                    ),
                });
            }
            input_bindings.push(book.binding.clone());
            slices.push(SleeveBookSlice {
                rebalance_at: book.binding.rebalance_at(),
                instruments: &book.instruments,
                weights: &book.weights,
            });
        }
        sleeve_slices_storage.push(slices);
    }

    let mut sleeve_refs: Vec<&[SleeveBookSlice<'_>]> = Vec::new();
    sleeve_refs
        .try_reserve_exact(sleeve_slices_storage.len())
        .map_err(|_| T4PortfolioError::ResourceLimit {
            detail: "unable to reserve sleeve slice references".into(),
        })?;
    for slices in &sleeve_slices_storage {
        sleeve_refs.push(slices.as_slice());
    }

    let allocation = match request.allocation() {
        PortfolioAllocationDecl::Equal => SleeveAllocation::Equal,
        PortfolioAllocationDecl::Fixed { weights } => SleeveAllocation::Fixed(weights.clone()),
    };
    let config = SleeveBlendConfig {
        allocation,
        // Historical T4 wire compatibility: UTC civil-date window projection.
        market_tz: MarketTz::Utc,
        window: Some(request.window()),
        max_rebalance_dates: Some(request.max_rebalance_dates()),
        max_assets: Some(request.max_assets()),
        max_target_cells: Some(request.max_target_cells()),
    };

    let blended: BlendedPortfolioTarget =
        blend_sleeves(&sleeve_refs, &config).map_err(|error| match error {
            // Preserve historical T4 InvalidRequest semantics for configured request cap breaches
            // while keeping allocator reservation failures as ResourceLimit.
            PortfolioError::ResourceLimit { detail } if detail.contains("configured cap") => {
                T4PortfolioError::InvalidRequest { detail }
            }
            other => T4PortfolioError::from(other),
        })?;

    let n_sleeves = sleeve_books.len();
    let mut date_bindings = Vec::new();
    date_bindings
        .try_reserve_exact(blended.dates.len())
        .map_err(|_| T4PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio date bindings".into(),
        })?;

    for (date_ordinal, &at) in blended.dates.iter().enumerate() {
        let mut active_opt_runs = Vec::new();
        active_opt_runs.try_reserve_exact(n_sleeves).map_err(|_| {
            T4PortfolioError::ResourceLimit {
                detail: "unable to reserve active OptRun roster".into(),
            }
        })?;
        let active_row =
            &blended.active_book_indices[date_ordinal * n_sleeves..(date_ordinal + 1) * n_sleeves];
        for (sleeve_ordinal, &book_index) in active_row.iter().enumerate() {
            let active = sleeve_books
                .get(sleeve_ordinal)
                .and_then(|books| books.get(book_index))
                .ok_or_else(|| T4PortfolioError::Internal {
                    reason: "blended active book index out of range".into(),
                })?;
            active_opt_runs.push(active.binding.opt_run_id().clone());
        }
        let binding = PortfolioDateBinding::new(at, active_opt_runs);
        binding.deterministic_fingerprint()?;
        date_bindings.push(binding);
    }

    let request_fingerprint = request.deterministic_fingerprint()?;
    let producer_code_hash = portfolio_producer_code_hash()?;
    PortfolioTargetSnapshot::new(PortfolioTargetInputs {
        request_fingerprint,
        allocation_weights: blended.allocation_weights,
        input_bindings,
        date_bindings,
        dates: blended.dates,
        instruments: blended.instruments,
        weights: blended.weights,
        producer_code_hash,
    })
}
