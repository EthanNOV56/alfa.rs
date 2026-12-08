//! CR-179 selected-revision regression using repeated genuine provider rows.
use super::*;
use alfars_core::time::Timestamp;
use parquet::arrow::ArrowWriter;

#[test]
#[ignore = "Copies a genuine CSI300 checkpoint into a fresh diagnostic directory"]
fn security_code_history_selected_revision_real() -> Result<(), UniverseError> {
    let _serial = crate::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let root = crate::testkit::require_tushare_root("code-history selected revision");
    let lease =
        crate::legacy::research::lake_lock::FetchLock::acquire(&root).map_err(listing::error)?;
    let manifest = std::env::var_os("ALFARS_CODE_HISTORY_MANIFEST")
        .ok_or_else(|| listing::error("manifest path required"))?;
    let owner = crate::legacy::research::security_code_history::load_security_code_history(
        Path::new(&manifest),
        "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29",
        "tushare_daily",
        None,
        crate::legacy::research::security_code_history::ACQUISITION_MAX_BYTES,
    )
    .map_err(listing::error)?;
    let at = Timestamp::from_micros(1_791_285_288_204_956);
    let day = Date::from_civil(2019, 12, 17).unwrap();
    let base = "000300.SH";
    let source = root.join("index_weight/000300.SH.parquet");
    let mut physical = Sha256::new();
    // Reserve three decoder-sized owners plus 64MiB for writer/indices/context
    // before decoding or duplicating the genuine checkpoint.
    let bound = crate::legacy::research::factor_coverage::inspect_file(
        &source,
        "index_weight",
        &mut physical,
        1024 * 1024 * 1024,
    )
    .map_err(listing::error)?;
    assert!(
        bound
            .checked_mul(3)
            .and_then(|b| b.checked_add(64 * 1024 * 1024))
            .unwrap()
            <= 4 * 1024 * 1024 * 1024
    );
    let batch = read_batch(&source, "index_weight original")?;
    let selected_date = (0..batch.num_rows())
        .filter_map(|row| {
            (cell_str(&batch, "index_code", row).as_deref() == Some(base))
                .then(|| cell_i64(&batch, "trade_date", row))
                .flatten()
        })
        .filter(|date| *date <= date_to_ymd(day))
        .max()
        .expect("genuine eligible snapshot");
    let selected_row = (0..batch.num_rows())
        .find(|row| {
            cell_str(&batch, "index_code", *row).as_deref() == Some(base)
                && cell_i64(&batch, "trade_date", *row) == Some(selected_date)
        })
        .unwrap();
    let future_row = (0..batch.num_rows())
        .find(|row| {
            cell_str(&batch, "index_code", *row).as_deref() == Some(base)
                && cell_i64(&batch, "trade_date", *row).is_some_and(|date| date > date_to_ymd(day))
        })
        .expect("genuine later snapshot");
    let normal = UniverseLake::from_root(root.clone())
        .with_security_code_history(Some(owner.clone()), Some(at))?;
    let expected = normal.index_members(base, day)?;
    assert_eq!(expected.len(), 300);
    let output = PathBuf::from(
        std::env::var_os("ALFARS_CODE_HISTORY_CONSUMER_OUTPUT")
            .ok_or_else(|| listing::error("output path required"))?,
    );
    std::fs::create_dir(&output).map_err(listing::error)?;
    for (name, repeated_row, should_reject) in [
        ("later-revision-repeat", future_row, false),
        ("selected-revision-repeat", selected_row, true),
    ] {
        let case = output.join(name);
        std::fs::create_dir(&case).map_err(listing::error)?;
        std::fs::create_dir(case.join("index_weight")).map_err(listing::error)?;
        let mut indices = (0..batch.num_rows())
            .map(|row| u32::try_from(row).unwrap())
            .collect::<Vec<_>>();
        indices.push(u32::try_from(repeated_row).unwrap());
        // Exact repetition of a provider observation; no invented field/date/code.
        let repeated =
            arrow::compute::take_record_batch(&batch, &arrow::array::UInt32Array::from(indices))
                .map_err(listing::error)?;
        let path = case.join("index_weight/000300.SH.parquet");
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(listing::error)?;
        let mut writer =
            ArrowWriter::try_new(file, repeated.schema(), None).map_err(listing::error)?;
        writer.write(&repeated).map_err(listing::error)?;
        writer.close().map_err(listing::error)?;
        drop(repeated);
        let lake = UniverseLake::from_root(case)
            .with_security_code_history(Some(owner.clone()), Some(at))?;
        let result = lake.index_members(base, day);
        if should_reject {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("duplicate canonical index constituent")
            );
        } else {
            assert_eq!(result?, expected);
        }
        println!(
            "CODE_HISTORY_SELECTED_REVISION case={name} original_row={repeated_row} reject={should_reject} selected_date={selected_date}"
        );
    }
    owner.validate_sources().map_err(listing::error)?;
    let mut closing = Sha256::new();
    // inspect_file includes the role in its digest, so both passes use one role.
    crate::legacy::research::factor_coverage::inspect_file(
        &source,
        "index_weight",
        &mut closing,
        1024 * 1024 * 1024,
    )
    .map_err(listing::error)?;
    assert_eq!(physical.finalize(), closing.finalize());
    drop(lease);
    Ok(())
}
