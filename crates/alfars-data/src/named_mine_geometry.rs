//! Explicit real-Data geometry diagnostic; no dense inputs or search execution.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::factor_coverage::DailyFactorCoverage;
use super::universe::UniverseDefinition;
use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate};

const MAX_CAP: u64 = 8 * 1024 * 1024 * 1024;
const METADATA_ALLOWANCE: u64 = 64 * 1024 * 1024;
const OUTPUT_FILE_CAP: u64 = 64 * 1024 * 1024;

struct BoundedWriter {
    file: File,
    bytes: u64,
    hash: Sha256,
}

impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let next = self
            .bytes
            .checked_add(bytes.len() as u64)
            .filter(|n| *n <= OUTPUT_FILE_CAP)
            .ok_or_else(|| io::Error::other("geometry output exceeds its file cap"))?;
        self.file.write_all(bytes)?;
        self.hash.update(bytes);
        self.bytes = next;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> (u64, String) {
    let mut writer = BoundedWriter {
        file: OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .expect("new geometry artifact must be writable without overwriting evidence"),
        bytes: 0,
        hash: Sha256::new(),
    };
    serde_json::to_writer(&mut writer, value).expect("bounded geometry serialization");
    writer.flush().expect("flush geometry artifact");
    writer.file.sync_all().expect("sync geometry artifact");
    (writer.bytes, format!("{:x}", writer.hash.finalize()))
}

fn absolute_env_path(name: &str) -> PathBuf {
    let path = PathBuf::from(std::env::var_os(name).expect("explicit geometry path required"));
    assert!(path.is_absolute(), "{name} must be absolute");
    path
}

#[derive(Serialize)]
struct RetainedAxis {
    dates: Vec<Date>,
    symbols: Vec<String>,
}

fn same_source(left: &DailyFactorCoverage, right: &DailyFactorCoverage) {
    assert_eq!(left.dataset, right.dataset, "dataset changed between scans");
    assert_eq!(left.source, right.source, "source changed between scans");
    assert_eq!(
        left.universe, right.universe,
        "universe changed between scans"
    );
    assert_eq!(
        left.listing_source, right.listing_source,
        "listing changed between scans"
    );
    assert_eq!(
        left.calendar_fingerprint, right.calendar_fingerprint,
        "calendar changed between scans"
    );
    assert_eq!(
        left.observation_versions, right.observation_versions,
        "observation versions changed between scans"
    );
}

#[test]
#[ignore = "explicit bounded full-axis Data inspection; no mining or economic evaluation"]
fn named_mine_geometry_real() {
    assert_eq!(
        std::env::var("ALFARS_RUN_NAMED_MINE_GEOMETRY").as_deref(),
        Ok("1")
    );
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .canonicalize()
        .expect("own worktree exists");
    let target = workspace
        .join("target")
        .canonicalize()
        .expect("own target exists");
    let config_path = absolute_env_path("ALFARS_NAMED_MINE_GEOMETRY_CONFIG")
        .canonicalize()
        .expect("geometry configuration exists");
    assert!(
        config_path.starts_with(&target),
        "configuration must be inside own target"
    );
    assert!(std::fs::metadata(&config_path).unwrap().len() <= 4 * 1024 * 1024);
    let output = absolute_env_path("ALFARS_NAMED_MINE_GEOMETRY_OUTPUT_DIR");
    assert!(
        !output.exists(),
        "use a fresh output directory; retain prior evidence"
    );
    let parent = output
        .parent()
        .expect("output has parent")
        .canonicalize()
        .unwrap();
    assert!(
        parent.starts_with(&target),
        "output must be inside own target"
    );
    std::fs::create_dir(&output).expect("create fresh geometry output directory");
    let output = output.canonicalize().unwrap();
    assert!(output.starts_with(&target));
    let cutoff_micros: u64 = std::env::var("ALFARS_NAMED_MINE_GEOMETRY_CUTOFF_MICROS")
        .expect("explicit fixed cutoff in microseconds required")
        .parse()
        .expect("cutoff must be unsigned microseconds");
    let cap: u64 = std::env::var("ALFARS_NAMED_MINE_GEOMETRY_CAP_BYTES")
        .expect("explicit geometry allocation cap required")
        .parse()
        .expect("allocation cap must be unsigned bytes");
    assert!((2 * METADATA_ALLOWANCE..=MAX_CAP).contains(&cap));
    let inspector_cap = cap.checked_sub(METADATA_ALLOWANCE).unwrap();
    let as_of = Timestamp::from_micros(cutoff_micros);
    let date = |year, month, day| Date::from_civil(year, month, day).unwrap();
    let windows = [
        (
            "train",
            DateRange::new(date(2010, 1, 1), date(2017, 12, 31)).unwrap(),
        ),
        (
            "validation",
            DateRange::new(date(2018, 1, 1), date(2019, 12, 31)).unwrap(),
        ),
        (
            "economic",
            DateRange::new(date(2010, 1, 1), date(2025, 12, 31)).unwrap(),
        ),
    ];
    assert!(
        ResearchCutoff::at(as_of)
            .admits_research_date(TradingDate::from_days(windows[2].1.end.days().into()))
    );
    // Configuration may contain credentials in unrelated domains: do not print
    // parser diagnostics or configuration bytes on failure.
    let env = match super::from_config(&config_path) {
        Ok(env) => env,
        Err(_) => panic!("Data configuration could not be assembled"),
    };
    let calendar = env.bound_calendar().expect("bound Data calendar required");
    let dataset = env.market_input("CN", Frequency::D1).unwrap().dataset();
    let root = super::config::configured_tushare_dataset_root(
        &env.dataset_sources,
        &env.tushare_roots,
        dataset,
    )
    .expect("configured CN daily TuShare source required");
    let universe = {
        let lease = super::tushare::state::FetchLock::acquire(Path::new(root))
            .expect("source lease for universe identity");
        let lake = env.universe_lake().unwrap();
        let base = lake.resolve_base("free_cap_top(4000)").unwrap();
        let value = UniverseDefinition {
            name: "named-mine-geometry-top4000-listed2y".into(),
            base_alias: "free_cap_top(4000)".into(),
            axis_fingerprint: lake.axis_fingerprint().unwrap(),
            ingredients: lake.ingredient_fingerprints(&base).unwrap(),
            base,
            excludes: vec!["listed_lt:2y".into()],
        };
        drop(lease);
        value
    };
    let fields: BTreeMap<String, String> = [
        ("open", "CNY"),
        ("close", "CNY"),
        ("prev_close", "CNY"),
        ("amount", "CNY"),
        ("volume", "shares"),
        ("vwap", "CNY"),
        ("adj_factor", "1"),
    ]
    .into_iter()
    .map(|(name, unit)| (name.into(), unit.into()))
    .collect();
    write_json(
        &output.join("declaration.json"),
        &serde_json::json!({
            "format_version":1, "source_build":alfars_core::provenance::source_build_id(),
            "cutoff_micros":cutoff_micros, "task_cap_bytes":cap,
            "inspector_cap_bytes":inspector_cap, "metadata_allowance_bytes":METADATA_ALLOWANCE,
            "output_file_cap_bytes":OUTPUT_FILE_CAP, "fields":fields, "universe":universe,
            "windows":windows, "lease_policy":"independent lease per coverage scan; exact source identity comparison",
            "dense_inputs_materialized":false, "provider_requests":0,
        }),
    );
    let mut baseline: Option<DailyFactorCoverage> = None;
    let mut axes = Vec::new();
    let mut summaries = Vec::new();
    for (name, window) in windows {
        println!("NAMED_MINE_GEOMETRY_BEGIN phase={name}");
        io::stdout().flush().unwrap();
        let coverage = env
            .daily_factor_coverage_as_of(&universe, &fields, window, inspector_cap, as_of)
            .unwrap_or_else(|error| panic!("{name} Data geometry inspection failed: {error:?}"));
        if let Some(prior) = &baseline {
            same_source(prior, &coverage);
        }
        let dates = coverage.days.iter().map(|day| day.date).collect::<Vec<_>>();
        assert_eq!(
            dates,
            calendar
                .semantics()
                .trading_days_in(window)
                .iter()
                .map(|d| d.date())
                .collect::<Vec<_>>()
        );
        assert_eq!(coverage.fields.len(), fields.len());
        let d = dates.len();
        let n = coverage.symbols.len();
        assert!(d > 0 && n > 0, "complete requested axes must be nonempty");
        let c = d.checked_mul(n).expect("cell count overflow");
        let members = coverage
            .days
            .iter()
            .try_fold(0usize, |sum, day| sum.checked_add(day.members))
            .expect("membership count overflow");
        let allocation = super::factor_inputs::daily_factor_input_allocation(
            d,
            n,
            fields.len(),
            members,
            inspector_cap,
        );
        let (retained_bytes, allocation_failure) = match allocation {
            Ok(bytes) => (Some(bytes), None),
            Err(error) => (None, Some(format!("{error:?}"))),
        };
        let filename = format!("{name}.coverage.json");
        let (bytes, sha256) = write_json(&output.join(&filename), &coverage);
        let summary = serde_json::json!({
            "phase":name, "window":window, "dates":d, "instruments":n,
            "first_session":dates.first(), "last_session":dates.last(),
            "cells":c, "membership_entries":members, "field_count":fields.len(),
            "required_retained_input_bytes":retained_bytes, "input_allocation_failure":allocation_failure,
            "largest_partition_allocation_bytes":coverage.largest_partition_allocation_bytes,
            "raw_available_days":coverage.days.iter().filter(|d| d.raw_available).count(),
            "observations_available_days":coverage.days.iter().filter(|d| d.observations_available).count(),
            "execution_available_days":coverage.days.iter().filter(|d| d.execution_available).count(),
            "days_with_issues":coverage.days.iter().filter(|d| !d.issues.is_empty()).count(),
            "minimum_members":coverage.days.iter().map(|d| d.members).min(),
            "maximum_members":coverage.days.iter().map(|d| d.members).max(),
            "dataset":coverage.dataset, "source":coverage.source,
            "content_fingerprint":coverage.content_fingerprint,
            "calendar_fingerprint":coverage.calendar_fingerprint,
            "listing_source":coverage.listing_source,
            "observation_versions":coverage.observation_versions,
            "coverage_file":filename, "coverage_bytes":bytes, "coverage_sha256":sha256,
        });
        write_json(&output.join(format!("{name}.summary.json")), &summary);
        println!(
            "NAMED_MINE_GEOMETRY phase={name} dates={d} instruments={n} cells={c} memberships={members} retained={retained_bytes:?}"
        );
        axes.push(RetainedAxis {
            dates,
            symbols: coverage.symbols.clone(),
        });
        summaries.push(summary);
        if baseline.is_none() {
            baseline = Some(coverage);
        }
        let retained = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &baseline, &axes, &summaries,
        ))
        .expect("canonical json len"); // policy: allow-expect
        assert!(
            retained as u64 <= METADATA_ALLOWANCE / 2,
            "retained diagnostic metadata exceeds reserved allowance"
        );
    }
    let symbol_subset = |left: &RetainedAxis, right: &RetainedAxis| {
        left.symbols
            .iter()
            .all(|symbol| right.symbols.binary_search(symbol).is_ok())
    };
    let different_symbols = |left: &RetainedAxis, right: &RetainedAxis| {
        left.symbols
            .iter()
            .filter(|symbol| right.symbols.binary_search(symbol).is_err())
            .count()
    };
    assert!(symbol_subset(&axes[0], &axes[2]) && symbol_subset(&axes[1], &axes[2]));
    write_json(
        &output.join("summary.json"),
        &serde_json::json!({
            "format_version":1, "status":"geometry_inspected_not_runtime_acceptance",
            "source_build":alfars_core::provenance::source_build_id(), "cutoff_micros":cutoff_micros,
            "phases":summaries, "source_identities_equal":true,
            "train_validation_instrument_axes_equal":axes[0].symbols == axes[1].symbols,
            "train_validation_date_axes_equal":axes[0].dates == axes[1].dates,
            "train_symbols_absent_from_validation":different_symbols(&axes[0], &axes[1]),
            "validation_symbols_absent_from_train":different_symbols(&axes[1], &axes[0]),
            "train_in_economic_axis":true, "validation_in_economic_axis":true,
            "dense_inputs_materialized":false, "provider_requests":0,
            "full_t2_feasibility_claim":false,
        }),
    );
}

#[test]
#[ignore = "one explicitly enabled, bounded listing-authority metadata diagnostic"]
fn named_mine_listing_authority_real() {
    if let Err(reason) = listing_authority::run() {
        // Errors crossing this boundary are fixed categories, never config,
        // environment values, provider credentials or arbitrary Data diagnostics.
        panic!("listing-authority diagnostic incomplete: {reason}");
    }
}

mod listing_authority {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::path::{Component, Path, PathBuf};

    use arrow::array::*;
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use serde::Serialize;
    use sha2::{Digest, Sha256};

    use super::super::{account_market, backup_listings, config, factor_coverage, tushare};
    use super::{DailyFactorCoverage, Frequency, Timestamp};

    type Result<T> = std::result::Result<T, &'static str>;
    const CAP: u64 = 8 * 1024 * 1024 * 1024;
    const META: u64 = 128 * 1024 * 1024;
    const FILE_CAP: u64 = 8 * 1024 * 1024;
    // Reserve 8 MiB for the two bounded log pumps and 1 MiB for observer
    // receipts/test listing, within the 32 MiB aggregate output allowance.
    const ARTIFACT_CAP: u64 = 23 * 1024 * 1024;
    const STATE_CAP: usize = 4 * 1024 * 1024;
    const CUTOFF: u64 = 1_792_368_000_000_000;
    const OBSERVED: &str = "20260920T035442712740900Z";
    const REQUESTED: [&str; 4] = ["000022.SZ", "001872.SZ", "000043.SZ", "300114.SZ"];
    const PINS: [(&str, &str); 5] = [
        (
            "named-mine-study/geometry/economic.coverage.json",
            "536ce7f36151ea22775e0d95144a44197caa126445f6fc691fdba75e08918c81",
        ),
        (
            "named-mine-study/geometry/declaration.json",
            "e117edc80d6bedab96d43069323c1951ea6b1c00b1a1015d055f9eb6da894f8f",
        ),
        (
            "named-mine-study/geometry/summary.json",
            "0b7580da72169d223fc1ab0bbeabdbd9cf16a70283696d318393a284f2e1777d",
        ),
        (
            "named-mine-study/geometry-process.json",
            "866b5ba96dcadd4cf6b6a6e888e0f9dff25e1f9081c2163a35f7a392deba1431",
        ),
        (
            "mining-simulations-2010-2025-release/feasibility.toml",
            "620efe06e53fa8f110d65bd3fc2c9fc7265d283bb8b9568bda751cf553ac1453",
        ),
    ];

    fn require(condition: bool, reason: &'static str) -> Result<()> {
        if condition { Ok(()) } else { Err(reason) }
    }

    fn grant(owners: &[u64]) -> Result<u64> {
        owners.iter().try_fold(CAP - META, |left, owner| {
            left.checked_sub(*owner)
                .ok_or("live logical owners exceed task cap")
        })
    }

    fn nofollow(root: &Path, path: &Path, directory: bool) -> Result<()> {
        let relative = path
            .strip_prefix(root)
            .map_err(|_| "source path escapes its root")?;
        let mut current = root.to_path_buf();
        for component in relative.components() {
            let Component::Normal(name) = component else {
                return Err("non-normal source path");
            };
            current.push(name);
            require(
                current.as_os_str().len() <= 4096,
                "source path exceeds limit",
            )?;
            let metadata = std::fs::symlink_metadata(&current)
                .map_err(|_| "required source path unavailable")?;
            require(
                !metadata.file_type().is_symlink(),
                "linked source path refused",
            )?;
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                require(
                    metadata.file_attributes() & 0x400 == 0,
                    "reparse source path refused",
                )?;
            }
            require(
                if current == path && !directory {
                    metadata.is_file()
                } else {
                    metadata.is_dir()
                },
                "source path has wrong file kind",
            )?;
        }
        Ok(())
    }

    fn absolute(name: &str, target: &Path) -> Result<PathBuf> {
        let path = PathBuf::from(std::env::var_os(name).ok_or("explicit absolute path missing")?);
        require(path.is_absolute(), "explicit path must be absolute")?;
        let path = path
            .canonicalize()
            .map_err(|_| "explicit input unavailable")?;
        require(path.starts_with(target), "input outside own target")?;
        nofollow(target, &path, false)?;
        Ok(path)
    }

    fn read_pin(target: &Path, relative: &str, expected: &str) -> Result<Vec<u8>> {
        let cap = if relative.ends_with(".toml") {
            STATE_CAP
        } else {
            FILE_CAP as usize
        };
        let bytes = account_market::read_regular_nofollow(target, relative, cap)
            .map_err(|_| "bounded pinned input read failed")?;
        require(
            format!("{:x}", Sha256::digest(&bytes)) == expected,
            "pinned input hash changed",
        )?;
        Ok(bytes)
    }

    struct Output {
        root: PathBuf,
        total: u64,
    }

    struct Sink<'a> {
        file: File,
        bytes: u64,
        hash: Sha256,
        total: &'a mut u64,
    }

    impl Write for Sink<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let count = bytes.len() as u64;
            let file_next = self
                .bytes
                .checked_add(count)
                .filter(|n| *n <= FILE_CAP)
                .ok_or_else(|| io::Error::other("diagnostic per-file output limit"))?;
            let total_next = self
                .total
                .checked_add(count)
                .filter(|n| *n <= ARTIFACT_CAP)
                .ok_or_else(|| io::Error::other("diagnostic aggregate output limit"))?;
            self.file.write_all(bytes)?;
            self.bytes = file_next;
            *self.total = total_next;
            self.hash.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Output {
        fn open(&mut self, name: &str) -> Result<Sink<'_>> {
            let file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(self.root.join(name))
                .map_err(|_| "exclusive diagnostic output creation failed")?;
            Ok(Sink {
                file,
                bytes: 0,
                hash: Sha256::new(),
                total: &mut self.total,
            })
        }
        fn json(&mut self, name: &str, value: &impl Serialize) -> Result<()> {
            let mut sink = self.open(name)?;
            sink.record(value)?;
            sink.file
                .sync_all()
                .map_err(|_| "diagnostic output sync failed")
        }
    }

    impl Sink<'_> {
        fn record(&mut self, value: &impl Serialize) -> Result<()> {
            serde_json::to_writer(&mut *self, value)
                .map_err(|_| "bounded evidence encoding failed")?;
            self.write_all(b"\n")
                .map_err(|_| "bounded evidence output failed")?;
            self.flush().map_err(|_| "evidence flush failed")
        }
    }

    // This is a logical retained-metadata check, not an allocator guarantee.
    // The exact pinned bytes are admitted before these trusted finite schemas
    // are parsed. Capacity is included for vectors/strings in the large owner.
    fn coverage_metadata(coverage: &DailyFactorCoverage) -> Result<u64> {
        let mut bytes = std::mem::size_of_val(coverage) as u64;
        let mut add = |n: usize| -> Result<()> {
            bytes = bytes
                .checked_add(n as u64)
                .ok_or("metadata size overflow")?;
            Ok(())
        };
        add(coverage
            .symbols
            .capacity()
            .checked_mul(std::mem::size_of::<String>())
            .ok_or("metadata size overflow")?)?;
        for symbol in &coverage.symbols {
            add(symbol.capacity())?;
        }
        add(coverage
            .days
            .capacity()
            .checked_mul(std::mem::size_of::<
                super::super::factor_coverage::DailyCoverageDay,
            >())
            .ok_or("metadata size overflow")?)?;
        for day in &coverage.days {
            add(day
                .issues
                .capacity()
                .checked_mul(std::mem::size_of::<String>())
                .ok_or("metadata size overflow")?)?;
            for issue in &day.issues {
                add(issue.capacity())?;
            }
            for key in day.observed_fields.keys() {
                add(128 + key.capacity())?;
            }
        }
        for (key, value) in &coverage.observation_versions {
            add(128 + key.capacity() + value.capacity())?;
        }
        for (key, value) in &coverage.fields {
            add(256 + key.capacity() + value.unit.capacity())?;
        }
        // Small remaining typed fields and BTree node overhead have a separate
        // serialization-derived logical allowance, with a checked multiplier.
        let wire = alfars_core::codec::canonical_json::canonical_json_exact_len(coverage)
            .map_err(|_| "metadata measurement failed")? as u64;
        bytes
            .checked_add(wire.checked_mul(4).ok_or("metadata size overflow")?)
            .ok_or("metadata size overflow")
    }

    fn config_metadata(config: &config::StartupConfig) -> Result<u64> {
        let mut bytes = std::mem::size_of_val(config) as u64;
        let mut add = |n: usize| -> Result<()> {
            bytes = bytes
                .checked_add(n as u64)
                .ok_or("configuration metadata overflow")?;
            Ok(())
        };
        add(config.scope.capacity())?;
        for value in [&config.calendar_source, &config.master_source]
            .into_iter()
            .flatten()
        {
            add(value.capacity())?;
        }
        for (key, value) in &config.routes {
            add(128 + key.capacity() + value.capacity())?;
        }
        add(config
            .instruments
            .capacity()
            .checked_mul(std::mem::size_of::<config::InstrumentSymbol>())
            .ok_or("configuration metadata overflow")?)?;
        for instrument in &config.instruments {
            add(instrument.symbol.capacity())?;
        }
        add(config
            .sources
            .capacity()
            .checked_mul(std::mem::size_of::<config::SourceDecl>())
            .ok_or("configuration metadata overflow")?)?;
        for source in &config.sources {
            add(source.name.capacity())?;
            add(source
                .params
                .capacity()
                .checked_mul(128)
                .ok_or("configuration metadata overflow")?)?;
            for (key, value) in &source.params {
                add(key.capacity() + value.capacity())?;
            }
            for (key, value) in &source.rename {
                add(128 + key.capacity() + value.capacity())?;
            }
            add(source
                .derive
                .capacity()
                .checked_mul(std::mem::size_of::<String>())
                .ok_or("configuration metadata overflow")?)?;
            for value in &source.derive {
                add(value.capacity())?;
            }
        }
        add(config
            .datasets
            .capacity()
            .checked_mul(std::mem::size_of::<config::DatasetDecl>())
            .ok_or("configuration metadata overflow")?)?;
        for dataset in &config.datasets {
            add(dataset.name.capacity() + dataset.source.capacity())?;
            add(dataset
                .partition_keys
                .capacity()
                .checked_mul(std::mem::size_of::<String>())
                .ok_or("configuration metadata overflow")?)?;
            for key in &dataset.partition_keys {
                add(key.capacity())?;
            }
        }
        add(config
            .market_inputs
            .capacity()
            .checked_mul(std::mem::size_of::<config::MarketInputBinding>())
            .ok_or("configuration metadata overflow")?)?;
        for binding in &config.market_inputs {
            add(4 * (binding.market().len() + binding.dataset().len()))?;
        }
        add(config
            .composites
            .capacity()
            .checked_mul(std::mem::size_of::<config::CompositeDecl>())
            .ok_or("configuration metadata overflow")?)?;
        for composite in &config.composites {
            add(composite.name.capacity() + composite.rule_version.capacity())?;
            for (key, value) in &composite.fields {
                add(128 + key.capacity() + value.capacity())?;
            }
        }
        add(config
            .rule_catalogs
            .capacity()
            .checked_mul(std::mem::size_of::<config::RuleCatalogBinding>())
            .ok_or("configuration metadata overflow")?)?;
        for catalog in &config.rule_catalogs {
            add(catalog.name.capacity()
                + catalog.root.capacity()
                + catalog.format.capacity()
                + catalog.relative_path.capacity())?;
            add(catalog
                .documents
                .capacity()
                .checked_mul(std::mem::size_of::<config::RuleDocumentBinding>())
                .ok_or("configuration metadata overflow")?)?;
            for document in &catalog.documents {
                add(document.url.capacity()
                    + document.sha256.capacity()
                    + document.relative_path.capacity())?;
            }
        }
        Ok(bytes)
    }

    // Guard every generic PIT resolver before its internal revision Vec can
    // grow. The normal selector still chooses the version; this guard does not.
    fn guard_versions(root: &Path, table: &str, logical: &Path) -> Result<usize> {
        let file = logical
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid logical file")?;
        let directory = root
            .join("pit")
            .join(table)
            .join(logical.parent().unwrap_or_else(|| Path::new("")))
            .join(format!("_file={file}"));
        nofollow(root, &directory, true)?;
        let mut count = 0usize;
        for entry in std::fs::read_dir(&directory).map_err(|_| "PIT directory unavailable")? {
            count = count
                .checked_add(1)
                .filter(|n| *n <= 256)
                .ok_or("PIT revision limit exceeded")?;
            let entry = entry.map_err(|_| "PIT directory entry unavailable")?;
            let path = entry.path();
            nofollow(root, &path, true)?;
            let name = entry.file_name();
            let observed = name
                .to_str()
                .and_then(|s| s.strip_prefix("observed_at="))
                .ok_or("malformed PIT revision directory")?;
            account_market::observed_at_micros(observed)
                .map_err(|_| "malformed PIT revision timestamp")?;
            let mut children = std::fs::read_dir(&path).map_err(|_| "PIT revision unavailable")?;
            let child = children
                .next()
                .ok_or("PIT revision is empty")?
                .map_err(|_| "PIT revision entry unavailable")?;
            require(
                child.file_name() == "data.parquet" && children.next().is_none(),
                "unexpected PIT revision contents",
            )?;
            nofollow(root, &child.path(), false)?;
        }
        require(count > 0, "PIT product has no revisions")?;
        Ok(count)
    }

    #[derive(PartialEq, Eq)]
    struct SourceStateWitness {
        state_sha256: String,
        index_revisions: usize,
        index_snapshot: (String, String, u64),
    }

    fn source_state(
        root: &Path,
        expected: &BTreeMap<String, String>,
        index_grant: u64,
    ) -> Result<SourceStateWitness> {
        let bytes = account_market::read_regular_nofollow(root, "_fetch_state.json", STATE_CAP)
            .map_err(|_| "bounded committed state read failed")?;
        {
            // FetchState's compatibility parser supplies defaults for a missing
            // envelope. This diagnostic must reject a malformed envelope before
            // delegating to that parser; drop the temporary before its next parse.
            let envelope: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|_| "committed state envelope malformed")?;
            require(
                envelope.get("version").and_then(serde_json::Value::as_u64) == Some(2)
                    && envelope
                        .get("tables")
                        .is_some_and(serde_json::Value::is_object),
                "committed state envelope version or tables malformed",
            )?;
            let retained = alfars_core::codec::canonical_json::canonical_json_exact_len(&envelope)
                .map_err(|_| "state envelope metadata measurement failed")?;
            require(
                (retained as u64)
                    .checked_mul(16)
                    .is_some_and(|n| n <= META / 4),
                "committed state envelope exceeds metadata allowance",
            )?;
        }
        let state = tushare::state::FetchState::from_bytes(&bytes)
            .map_err(|_| "committed state malformed")?;
        require(state.version == 2, "unsupported committed state version")?;
        let retained = alfars_core::codec::canonical_json::canonical_json_exact_len(&state.tables)
            .map_err(|_| "state metadata measurement failed")?;
        require(
            (retained as u64)
                .checked_mul(16)
                .is_some_and(|n| n <= META / 4),
            "committed state metadata exceeds allowance",
        )?;
        let mut selected_index = None;
        for (table, observed) in expected {
            require(
                account_market::observed_at_micros(observed)
                    .map_err(|_| "retained observation malformed")?
                    <= CUTOFF,
                "retained source observation exceeds research cutoff",
            )?;
            if table == "index_weight/000300.SH" {
                // CR-114 publishes this logical product independently of the
                // table-wide pending run. Reuse the production shard check.
                let logical = tushare::hive::checkpoint_logical_path("000300.SH")
                    .map_err(|_| "index logical path invalid")?;
                let revisions = guard_versions(root, "index_weight", &logical)?;
                nofollow(root, &root.join("index_weight/000300.SH.parquet"), false)?;
                let actual = factor_coverage::selected_index_snapshot(root, index_grant)
                    .map_err(|_| "selected index source comparison failed or exceeds grant")?;
                require(
                    actual.0.as_str() == observed.as_str(),
                    "index observation changed",
                )?;
                selected_index = Some((revisions, actual));
            } else {
                let entry = state
                    .tables
                    .get(table)
                    .ok_or("captured source table missing")?;
                require(
                    !entry.contains_key("pending_run"),
                    "pending source fetch refused",
                )?;
                let actual = entry
                    .get("last_observed_at")
                    .and_then(|value| value.as_str())
                    .ok_or("committed observation missing or malformed")?;
                account_market::observed_at_micros(actual)
                    .map_err(|_| "committed observation malformed")?;
                require(actual == observed, "committed source observation changed")?;
            }
        }
        let (index_revisions, index_snapshot) =
            selected_index.ok_or("captured selected index missing")?;
        Ok(SourceStateWitness {
            state_sha256: format!("{:x}", Sha256::digest(&bytes)),
            index_revisions,
            index_snapshot,
        })
    }

    fn inspect(root: &Path, path: &Path, allowance: u64) -> Result<(u64, String)> {
        nofollow(root, path, false)?;
        let mut digest = Sha256::new();
        let bound = factor_coverage::inspect_file(
            path,
            "listing diagnostic source",
            &mut digest,
            allowance,
        )
        .map_err(|_| "source Parquet preflight failed or exceeds grant")?;
        require(bound > 0, "required Parquet source absent")?;
        Ok((bound, format!("{:x}", digest.finalize())))
    }

    fn code(value: &str) -> bool {
        value.len() == 9
            && value.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            && matches!(&value[6..], ".SH" | ".SZ" | ".BJ")
    }

    fn string(array: &dyn Array, row: usize) -> Option<&str> {
        if array.is_null(row) {
            return None;
        }
        match array.data_type() {
            DataType::Utf8 => array
                .as_any()
                .downcast_ref::<StringArray>()
                .map(|a| a.value(row)),
            DataType::LargeUtf8 => array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map(|a| a.value(row)),
            DataType::Utf8View => array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .map(|a| a.value(row)),
            _ => None,
        }
    }

    #[derive(Serialize)]
    struct IdentifierShape<'a> {
        kind: &'static str,
        product: &'static str,
        row: usize,
        identifier: &'a str,
        byte_length: usize,
        matches_union_grammar: bool,
    }

    fn codes(
        batch: &RecordBatch,
        evidence: &mut Sink<'_>,
        product: &'static str,
    ) -> Result<BTreeMap<String, usize>> {
        require(
            (batch.num_rows() as u64)
                .checked_mul(512)
                .is_some_and(|n| n <= META / 8),
            "primary code map exceeds metadata allowance",
        )?;
        let array = batch
            .column_by_name("ts_code")
            .ok_or("primary ts_code column absent")?;
        let mut codes = BTreeMap::new();
        for row in 0..batch.num_rows() {
            let value = string(array.as_ref(), row).ok_or("primary ts_code null or unsupported")?;
            if value.len() > 256 {
                evidence.record(&serde_json::json!({
                    "kind": "oversized_primary_identifier", "product": product,
                    "row": row, "byte_length": value.len(),
                    "sha256": format!("{:x}", Sha256::digest(value.as_bytes())),
                }))?;
                return Err("primary ts_code exceeds metadata allowance");
            }
            if !code(value) {
                evidence.record(&IdentifierShape {
                    kind: "primary_identifier_shape",
                    product,
                    row,
                    identifier: value,
                    byte_length: value.len(),
                    matches_union_grammar: false,
                })?;
            }
            // Production listing keys are exact non-null strings. This map
            // preserves unusual and empty keys without assigning them meaning.
            require(
                codes.insert(value.to_owned(), row).is_none(),
                "duplicate primary ts_code",
            )?;
        }
        Ok(codes)
    }

    #[derive(Serialize)]
    #[serde(untagged)]
    enum Scalar<'a> {
        String(&'a str),
        Signed(i64),
        Unsigned(u64),
        Bool(bool),
        Float(f64),
    }

    #[derive(Serialize)]
    struct Cell<'a> {
        kind: &'static str,
        product: &'static str,
        symbol: &'a str,
        column: &'a str,
        arrow_type: String,
        nullable: bool,
        status: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        value: Option<Scalar<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        float_bits: Option<String>,
    }

    fn rows(
        sink: &mut Sink<'_>,
        product: &'static str,
        batch: Option<&RecordBatch>,
        index: &BTreeMap<String, usize>,
    ) -> Result<bool> {
        let mut complete = true;
        for symbol in REQUESTED {
            let row = index.get(symbol).copied();
            sink.record(&serde_json::json!({"kind":"requested_row", "product":product, "symbol":symbol,
                "status":if batch.is_none() { "product_absent" } else if row.is_none() { "row_absent" } else { "row_present" }}))?;
            let (Some(batch), Some(row)) = (batch, row) else {
                continue;
            };
            require(
                batch.num_columns() <= 256,
                "requested row schema exceeds column limit",
            )?;
            let schema = batch.schema();
            for (field, array) in schema.fields().iter().zip(batch.columns()) {
                require(
                    field.name().len() <= 4096,
                    "requested column name exceeds limit",
                )?;
                let mut cell = Cell {
                    kind: "requested_cell",
                    product,
                    symbol,
                    column: field.name(),
                    arrow_type: format!("{:?}", field.data_type()),
                    nullable: field.is_nullable(),
                    status: "typed_value",
                    value: None,
                    float_bits: None,
                };
                require(
                    cell.arrow_type.len() <= 4096,
                    "requested type description exceeds limit",
                )?;
                if array.is_null(row) || field.data_type() == &DataType::Null {
                    cell.status = "value_null";
                } else {
                    macro_rules! integer {
                        ($ty:ty, $variant:ident, $cast:ty) => {
                            array
                                .as_any()
                                .downcast_ref::<$ty>()
                                .map(|a| Scalar::$variant(a.value(row) as $cast))
                        };
                    }
                    cell.value = match field.data_type() {
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                            string(array.as_ref(), row).map(Scalar::String)
                        }
                        DataType::Int8 => integer!(Int8Array, Signed, i64),
                        DataType::Int16 => integer!(Int16Array, Signed, i64),
                        DataType::Int32 => integer!(Int32Array, Signed, i64),
                        DataType::Int64 => integer!(Int64Array, Signed, i64),
                        DataType::UInt8 => integer!(UInt8Array, Unsigned, u64),
                        DataType::UInt16 => integer!(UInt16Array, Unsigned, u64),
                        DataType::UInt32 => integer!(UInt32Array, Unsigned, u64),
                        DataType::UInt64 => integer!(UInt64Array, Unsigned, u64),
                        DataType::Boolean => array
                            .as_any()
                            .downcast_ref::<BooleanArray>()
                            .map(|a| Scalar::Bool(a.value(row))),
                        DataType::Float32 => {
                            array.as_any().downcast_ref::<Float32Array>().and_then(|a| {
                                let value = a.value(row);
                                cell.float_bits = Some(format!("{:08x}", value.to_bits()));
                                if value.is_finite() {
                                    Some(Scalar::Float(value.into()))
                                } else {
                                    cell.status = "malformed_nonfinite";
                                    None
                                }
                            })
                        }
                        DataType::Float64 => {
                            array.as_any().downcast_ref::<Float64Array>().and_then(|a| {
                                let value = a.value(row);
                                cell.float_bits = Some(format!("{:016x}", value.to_bits()));
                                if value.is_finite() {
                                    Some(Scalar::Float(value))
                                } else {
                                    cell.status = "malformed_nonfinite";
                                    None
                                }
                            })
                        }
                        _ => {
                            cell.status = "unsupported_type";
                            None
                        }
                    };
                    if cell.value.is_none() && cell.status == "typed_value" {
                        cell.status = "malformed_physical_type";
                    }
                    if let Some(Scalar::String(value)) = &cell.value {
                        require(
                            value.len() <= 128 * 1024,
                            "requested cell exceeds evidence limit",
                        )?;
                    }
                    if matches!(field.name().as_str(), "list_date" | "delist_date") {
                        let valid = match &cell.value {
                            Some(Scalar::String(value)) => {
                                value.len() == 8
                                    && chrono::NaiveDate::parse_from_str(value, "%Y%m%d").is_ok()
                            }
                            Some(Scalar::Signed(value)) => {
                                chrono::NaiveDate::parse_from_str(&value.to_string(), "%Y%m%d")
                                    .is_ok()
                            }
                            Some(Scalar::Unsigned(value)) => {
                                chrono::NaiveDate::parse_from_str(&value.to_string(), "%Y%m%d")
                                    .is_ok()
                            }
                            _ => false,
                        };
                        if !valid && cell.status == "typed_value" {
                            cell.status = "malformed_date";
                        }
                    }
                    complete &= cell.status == "typed_value";
                }
                sink.record(&cell)?;
            }
            for name in ["ts_code", "list_date", "delist_date", "list_status"] {
                if schema.index_of(name).is_err() {
                    sink.record(&serde_json::json!({"kind":"requested_cell", "product":product, "symbol":symbol, "column":name, "status":"column_absent"}))?;
                }
            }
        }
        Ok(complete)
    }

    fn executable_hash() -> Result<String> {
        let path = std::env::current_exe().map_err(|_| "executable identity unavailable")?;
        let mut file = File::open(path).map_err(|_| "executable identity unreadable")?;
        let mut hash = Sha256::new();
        let mut buffer = [0u8; 65536];
        loop {
            let count = file
                .read(&mut buffer)
                .map_err(|_| "executable hash failed")?;
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    pub(super) fn run() -> Result<()> {
        require(
            cfg!(debug_assertions),
            "diagnostic requires the declared debug profile",
        )?;
        require(
            cfg!(feature = "gpu"),
            "diagnostic requires the declared gpu build feature",
        )?;
        require(
            std::env::var("ALFARS_RUN_NAMED_MINE_LISTING_AUTHORITY").as_deref() == Ok("1"),
            "explicit diagnostic opt-in required",
        )?;
        let target = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .canonicalize()
            .map_err(|_| "own target unavailable")?;
        let config_path = absolute("ALFARS_NAMED_MINE_LISTING_CONFIG", &target)?;
        let coverage_path = absolute("ALFARS_NAMED_MINE_LISTING_INPUT", &target)?;
        require(
            config_path == target.join(PINS[4].0) && coverage_path == target.join(PINS[0].0),
            "explicit input paths differ from pinned paths",
        )?;
        let mut coverage_bytes = None;
        for (index, (relative, hash)) in PINS.iter().enumerate() {
            let bytes = read_pin(&target, relative, hash)?;
            if index == 0 {
                require(bytes.len() == 1_345_556, "retained coverage length changed")?;
                coverage_bytes = Some(bytes);
            }
        }
        let bytes = coverage_bytes.ok_or("retained coverage missing")?;
        let coverage: DailyFactorCoverage =
            serde_json::from_slice(&bytes).map_err(|_| "pinned typed coverage malformed")?;
        let metadata_bytes = coverage_metadata(&coverage)?
            .checked_add(bytes.capacity() as u64)
            .ok_or("metadata size overflow")?;
        require(
            metadata_bytes < META / 4,
            "retained coverage metadata exceeds allowance",
        )?;
        drop(bytes);
        require(
            coverage.symbols.len() == 5096
                && coverage.symbols.windows(2).all(|p| p[0] < p[1])
                && coverage.symbols.iter().all(|s| code(s)),
            "retained complete symbol union invalid",
        )?;
        require(
            coverage.days.len() == 3886,
            "retained economic day count changed",
        )?;
        require(
            coverage
                .observation_versions
                .get("stock_basic")
                .map(String::as_str)
                == Some(OBSERVED),
            "retained primary observation changed",
        )?;
        require(
            coverage.calendar_fingerprint
                == "4a1fd5cefd65aaaf7290f3f95aeb747b74a92449bb072f52e631907f41f64cad",
            "retained calendar fingerprint changed",
        )?;
        let listing = coverage
            .listing_source
            .as_ref()
            .ok_or("retained age identity absent")?;
        require(
            listing.as_of.micros() == CUTOFF
                && listing.fingerprint
                    == "5abe84bdfa5632d9dec42571e8c4feb3b3616a875ea80f91be9d5ebcda80f23e"
                && listing.latest_observation_micros == 1_790_907_614_129_259,
            "retained age identity changed",
        )?;
        let output_path = PathBuf::from(
            std::env::var_os("ALFARS_NAMED_MINE_LISTING_OUTPUT_DIR")
                .ok_or("explicit output path required")?,
        );
        require(
            output_path.is_absolute() && !output_path.exists(),
            "fresh absolute output directory required",
        )?;
        let parent = output_path
            .parent()
            .ok_or("output parent missing")?
            .canonicalize()
            .map_err(|_| "output parent unavailable")?;
        require(
            parent == target.join("named-mine-study")
                && output_path
                    .file_name()
                    .is_some_and(|name| name == "listing-authority-attempt3"),
            "output outside dedicated own target directory",
        )?;
        nofollow(&target, &parent, true)?;
        std::fs::create_dir(&output_path)
            .map_err(|_| "exclusive output directory creation failed")?;
        let mut output = Output {
            root: output_path,
            total: 0,
        };
        output.json("declaration.json", &serde_json::json!({"format_version":1, "source_build":alfars_core::provenance::source_build_id(), "executable_sha256":executable_hash()?, "profile":"debug", "cutoff_micros":CUTOFF, "inputs":PINS, "union_symbols":5096, "requested_symbols":REQUESTED, "task_logical_cap_bytes":CAP, "metadata_allowance_bytes":META, "retained_coverage_logical_bytes":metadata_bytes, "output_file_cap_bytes":FILE_CAP, "artifact_cap_bytes":ARTIFACT_CAP, "aggregate_output_cap_bytes":32*1024*1024, "log_reservation_bytes":8*1024*1024, "observer_metadata_reservation_bytes":1024*1024, "physical_allocator_bound_claim":false, "full_membership_rescan":false, "financial_authority_changed":false, "provider_requests":0}))?;
        let mut evidence = output.open("evidence.jsonl")?;
        let config =
            config::load_config(&config_path).map_err(|_| "Data configuration parse failed")?;
        let config_bytes = config_metadata(&config)?;
        // Config capacities are inspected directly; the multiplier reserves
        // logical room for assembly's cloned registries/source declarations.
        // It is not a physical allocator/transient-capacity assertion.
        require(
            config_bytes.checked_mul(16).is_some_and(|n| n <= META / 8),
            "configuration and assembly metadata exceed allowance",
        )?;
        evidence.record(&serde_json::json!({"kind":"metadata_allowance", "config_retained_logical_bytes":config_bytes,
            "config_and_assembly_reserved_bytes":META/8, "coverage_reserved_bytes":META/4,
            "committed_state_reserved_bytes":META/4, "map_directory_and_evidence_reserved_bytes":3*META/8,
            "physical_allocator_bound_claim":false}))?;
        let bindings = config
            .market_inputs
            .iter()
            .filter(|b| b.market() == "CN" && b.frequency() == Frequency::D1)
            .collect::<Vec<_>>();
        require(bindings.len() == 1, "exactly one CN daily dataset required")?;
        let dataset = config
            .datasets
            .iter()
            .find(|d| d.name == bindings[0].dataset())
            .ok_or("configured dataset missing")?;
        require(
            dataset.frequency == Frequency::D1 && dataset.name == coverage.dataset,
            "configured dataset differs from retained source",
        )?;
        let source = config
            .sources
            .iter()
            .find(|s| s.name == dataset.source)
            .ok_or("configured source missing")?;
        require(
            source.kind == config::SourceKind::Tushare
                && source.name == coverage.source
                && config.calendar_source.as_ref() == Some(&source.name),
            "configured source/calendar differs from retained source",
        )?;
        let root_string = source
            .params
            .get("root")
            .ok_or("configured source root missing")?;
        let configured_root = Path::new(root_string);
        require(
            configured_root.is_absolute(),
            "configured source root must be absolute",
        )?;
        let root = configured_root
            .canonicalize()
            .map_err(|_| "configured source root unavailable")?;
        require(root.is_dir(), "configured source root must already exist")?;
        let lease =
            tushare::state::FetchLock::acquire(&root).map_err(|_| "source lease unavailable")?;
        let source_witness = source_state(&root, &coverage.observation_versions, grant(&[])?)?;
        let calendar_path = tushare::hive::full_product(&root.join("hive"), "trade_cal");
        let (calendar_bytes, calendar_hash) = inspect(&root, &calendar_path, grant(&[])?)?;
        let env = config::assemble(&config).map_err(|_| "Data configuration assembly failed")?;
        let calendar = env
            .bound_calendar()
            .map_err(|_| "bound calendar unavailable")?;
        require(
            calendar.lineage().source() == coverage.source
                && calendar.lineage().content_fingerprint() == coverage.calendar_fingerprint,
            "bound calendar identity changed",
        )?;
        require(
            env.market_input("CN", Frequency::D1)
                .map_err(|_| "assembled market binding unavailable")?
                .dataset()
                == coverage.dataset,
            "assembled dataset changed",
        )?;
        let actual_root = config::configured_tushare_dataset_root(
            &env.dataset_sources,
            &env.tushare_roots,
            &coverage.dataset,
        )
        .ok_or("assembled source unavailable")?;
        require(
            Path::new(actual_root)
                .canonicalize()
                .map_err(|_| "assembled source root unavailable")?
                == root,
            "assembled source root changed",
        )?;
        let logical = tushare::hive::full_logical_path("stock_basic")
            .map_err(|_| "primary logical product invalid")?;
        let revisions = guard_versions(&root, "stock_basic", &logical)?;
        let cutoff =
            account_market::compact_cutoff(CUTOFF).map_err(|_| "research cutoff invalid")?;
        let selected =
            tushare::hive::pit_file_as_of(&root.join("pit"), "stock_basic", &logical, OBSERVED)
                .map_err(|_| "coverage PIT selection failed")?
                .ok_or("coverage PIT source absent")?;
        let at_research =
            tushare::hive::pit_file_as_of(&root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(|_| "research PIT selection failed")?
                .ok_or("research PIT source absent")?;
        require(
            selected.0 == OBSERVED && at_research == selected,
            "coverage and research primary selections differ",
        )?;
        let (primary_bytes, primary_hash) = inspect(&root, &selected.1, grant(&[calendar_bytes])?)?;
        let lake = env
            .universe_lake()
            .map_err(|_| "listing lake unavailable")?
            .with_listing_cutoff_under_lease(
                Timestamp::from_micros(CUTOFF),
                grant(&[calendar_bytes])? as usize,
                &lease,
            )
            .map_err(|_| "age context rebinding failed")?;
        require(
            lake.listing_source() == coverage.listing_source.as_ref(),
            "age source identity changed",
        )?;
        let listing_bytes = lake.listing_retained_bytes() as u64;
        evidence.record(&serde_json::json!({"kind":"source_binding", "dataset":coverage.dataset, "source":coverage.source, "observations":coverage.observation_versions, "state_sha256":source_witness.state_sha256, "selected_index_witness":source_witness.index_snapshot, "index_revisions":source_witness.index_revisions, "calendar_fingerprint":coverage.calendar_fingerprint, "calendar_logical_bytes":calendar_bytes, "age_source":lake.listing_source(), "age_retained_logical_bytes":listing_bytes, "primary_revisions":revisions, "coverage_selected_observation":selected.0, "research_selected_observation":at_research.0}))?;
        // The primary batch and its IPC identity scratch share this admitted
        // preflight workspace. Calendar/listing owners remain separately charged.
        require(
            primary_bytes <= grant(&[calendar_bytes, listing_bytes])?,
            "primary decode exceeds remaining grant",
        )?;
        let cfg = account_market::pit_config(root.to_str().ok_or("source root is not UTF-8")?);
        let (primary, identity, observed_micros) =
            account_market::full_pit_snapshot("stock_basic", OBSERVED, &cfg)
                .map_err(|_| "selected primary decode failed")?;
        require(
            observed_micros
                == account_market::observed_at_micros(OBSERVED)
                    .map_err(|_| "primary observation invalid")?,
            "decoded primary observation differs",
        )?;
        let primary_codes = codes(&primary, &mut evidence, "selected_pit")?;
        let missing = coverage
            .symbols
            .iter()
            .filter(|s| !primary_codes.contains_key(*s))
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut set_hash = Sha256::new();
        set_hash.update(b"alfars.listing-authority-missing.v1\0");
        for symbol in &missing {
            set_hash.update((symbol.len() as u64).to_le_bytes());
            set_hash.update(symbol.as_bytes());
            evidence.record(
                &serde_json::json!({"kind":"missing_primary_union_symbol", "symbol":symbol}),
            )?;
        }
        let missing_hash = format!("{:x}", set_hash.finalize());
        evidence.record(&serde_json::json!({"kind":"primary_inventory", "union_count":coverage.symbols.len(), "primary_count":primary_codes.len(), "union_present_count":coverage.symbols.len()-missing.len(), "missing_count":missing.len(), "missing_set_sha256":missing_hash, "selected_pit_identity":identity, "selected_file_digest":primary_hash, "selected_logical_bytes":primary_bytes}))?;
        let primary_rows_complete = rows(
            &mut evidence,
            "selected_pit",
            Some(&primary),
            &primary_codes,
        )?;
        let current_path = tushare::hive::full_product(&root.join("hive"), "stock_basic");
        let current_present = current_path
            .try_exists()
            .map_err(|_| "current source presence check failed")?;
        let (current_equal, current_rows_complete, current_witness) = if current_present {
            let (current_bytes, current_hash) = inspect(
                &root,
                &current_path,
                grant(&[calendar_bytes, listing_bytes, primary_bytes])?,
            )?;
            let current = tushare::hive::read_parquet(&current_path)
                .map_err(|_| "current primary decode failed")?;
            let current_codes = codes(&current, &mut evidence, "current_hive")?;
            let complete = rows(
                &mut evidence,
                "current_hive",
                Some(&current),
                &current_codes,
            )?;
            let equal = current.schema() == primary.schema()
                && current.num_rows() == primary.num_rows()
                && current
                    .columns()
                    .iter()
                    .zip(primary.columns())
                    .all(|(a, b)| a.as_ref() == b.as_ref());
            evidence.record(&serde_json::json!({"kind":"current_consistency", "status":if equal {"exact_schema_and_content_match"} else {"schema_or_content_mismatch"}, "current_file_digest":current_hash, "current_logical_bytes":current_bytes}))?;
            (equal, complete, Some((current_bytes, current_hash)))
        } else {
            rows(&mut evidence, "current_hive", None, &BTreeMap::new())?;
            evidence.record(
                &serde_json::json!({"kind":"current_consistency", "status":"product_absent"}),
            )?;
            (false, false, None)
        };
        drop(primary_codes);
        drop(primary);
        let mut requested = missing.clone();
        requested.extend(REQUESTED.iter().map(|s| s.to_string()));
        require(
            (requested.len() as u64)
                .checked_mul(1024)
                .is_some_and(|n| n <= META / 8),
            "supplementary query metadata exceeds allowance",
        )?;
        let (backup, backup_hash, backup_peak, backup_latest) =
            backup_listings::scan_listing_dates(
                &root,
                &cutoff,
                grant(&[calendar_bytes, listing_bytes])? as usize,
                |s| requested.contains(s),
            )
            .map_err(|_| "bounded backup listing query failed")?;
        require(backup_latest <= CUTOFF, "backup observation exceeds cutoff")?;
        for symbol in &requested {
            evidence.record(&serde_json::json!({"kind":"backup_validated_listing_date", "symbol":symbol, "status":if backup.contains_key(symbol) {"validated_date_found"} else {"no_validated_date_found"}, "validated_date":backup.get(symbol), "unresolved_limitation":"the scanner does not distinguish absent backup rows from omitted zero sentinels", "execution_authority":false}))?;
        }
        evidence.record(&serde_json::json!({"kind":"backup_query_identity", "filtered_query_fingerprint":backup_hash, "latest_observation_micros":backup_latest, "query_count":requested.len(), "validated_date_count":backup.len(), "logical_peak_bytes":backup_peak, "full_age_context_identity":coverage.listing_source}))?;
        let backup_retained = (backup.len() as u64)
            .checked_mul(512)
            .ok_or("backup retained size overflow")?;
        let reopened = backup_listings::scan_listing_dates(
            &root,
            &cutoff,
            grant(&[calendar_bytes, listing_bytes, backup_retained])? as usize,
            |s| requested.contains(s),
        )
        .map_err(|_| "backup source recheck failed")?;
        require(
            reopened.0 == backup && reopened.1 == backup_hash && reopened.3 == backup_latest,
            "backup source changed under lease",
        )?;
        drop(reopened);
        require(
            source_state(
                &root,
                &coverage.observation_versions,
                grant(&[calendar_bytes, listing_bytes, backup_retained])?,
            )? == source_witness,
            "committed state or selected index changed under lease",
        )?;
        require(
            inspect(
                &root,
                &calendar_path,
                grant(&[calendar_bytes, listing_bytes, backup_retained])?,
            )?
            .1 == calendar_hash,
            "calendar source bytes changed",
        )?;
        guard_versions(&root, "stock_basic", &logical)?;
        let final_selected =
            tushare::hive::pit_file_as_of(&root.join("pit"), "stock_basic", &logical, &cutoff)
                .map_err(|_| "final primary selection failed")?;
        require(
            final_selected == Some(selected.clone()),
            "primary selection changed under lease",
        )?;
        require(
            inspect(
                &root,
                &selected.1,
                grant(&[calendar_bytes, listing_bytes, backup_retained])?,
            )?
            .1 == primary_hash,
            "selected primary bytes changed",
        )?;
        if let Some((_, hash)) = current_witness {
            require(
                inspect(
                    &root,
                    &current_path,
                    grant(&[calendar_bytes, listing_bytes, backup_retained])?,
                )?
                .1 == hash,
                "current primary bytes changed",
            )?;
        } else {
            require(
                !current_path.exists(),
                "current primary appeared under lease",
            )?;
        }
        let complete = primary_rows_complete && current_rows_complete && current_equal;
        evidence.record(&serde_json::json!({"kind":"completion", "status":if complete {"complete_metadata_inventory"} else {"incomplete_evidence_or_source_consistency"}, "all_union_symbols_accounted":true, "union_count":5096, "missing_count":missing.len(), "requested_row_status_records":8, "source_rechecks_equal":true}))?;
        evidence
            .file
            .sync_all()
            .map_err(|_| "evidence sync failed")?;
        let evidence_bytes = evidence.bytes;
        let evidence_hash = format!("{:x}", evidence.hash.clone().finalize());
        drop(evidence);
        require(
            complete,
            "requested typed evidence or source consistency incomplete; evidence retained",
        )?;
        output.json("summary.json", &serde_json::json!({"format_version":1, "status":"complete_metadata_inventory", "source_build":alfars_core::provenance::source_build_id(), "cutoff_micros":CUTOFF, "union_count":5096, "all_union_symbols_accounted":true, "union_present_count":5096-missing.len(), "missing_count":missing.len(), "missing_set_sha256":missing_hash, "missing_set_complete":true, "requested_symbols":REQUESTED, "requested_row_status_records":8, "selected_current_schema_and_content_equal":true, "source_rechecks_equal":true, "age_source":coverage.listing_source, "backup_filtered_query_fingerprint":backup_hash, "backup_latest_observation_micros":backup_latest, "evidence_bytes":evidence_bytes, "evidence_sha256":evidence_hash, "financial_authority_changed":false, "strict_economic_availability_claim":false, "physical_allocator_bound_claim":false}))?;
        drop(lake);
        drop(calendar);
        drop(env);
        drop(lease);
        println!(
            "LISTING_AUTHORITY_COMPLETE union=5096 missing={} requested_rows=8",
            missing.len()
        );
        Ok(())
    }
}
