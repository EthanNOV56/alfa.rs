use std::collections::BTreeSet;
use std::collections::HashSet;

use super::{
    DataVersion, DatasetHandle, DigestIdError, FieldName, InstrumentId, SchemaVersion, Sha256Hex,
    SourceId, StorageHandle, is_valid_sha256_hex, parse_freq, split_field,
    stable_category_hash_i64, validate_sha256_hex,
};
use crate::time::{Frequency, Timestamp};

#[test]
fn scalar_ids_const_constructors_and_accessors() {
    const INST: InstrumentId = InstrumentId::new(42);
    const SRC: SourceId = SourceId::new(7);
    const DS: DatasetHandle = DatasetHandle::new(11);
    const ST: StorageHandle = StorageHandle::new(99);
    const SCHEMA: SchemaVersion = SchemaVersion::new(2, 5);

    assert_eq!(INST.as_u64(), 42);
    assert_eq!(SRC.as_u64(), 7);
    assert_eq!(DS.as_u64(), 11);
    assert_eq!(ST.as_u64(), 99);
    assert_eq!(SCHEMA, SchemaVersion { major: 2, minor: 5 });

    assert!(InstrumentId::new(1) < InstrumentId::new(2));
    assert!(SourceId::new(1) < SourceId::new(2));
    assert!(DatasetHandle::new(1) < DatasetHandle::new(2));
    assert!(StorageHandle::new(1) < StorageHandle::new(2));
    assert!(SchemaVersion::new(1, 9) < SchemaVersion::new(2, 0));

    let dv = DataVersion::new(DS, "fp-v1", Timestamp::from_micros(1234));
    assert_eq!(dv.dataset, DS);
    assert_eq!(dv.schema, SchemaVersion::new(1, 0));
    assert_eq!(dv.fingerprint, "fp-v1");
    assert_eq!(dv.created_at, Timestamp::from_micros(1234));
    assert!(dv.supersedes.is_none());

    let dv_owned = DataVersion::new(DS, String::from("fp-v1"), Timestamp::from_micros(1234));
    assert_eq!(dv, dv_owned);

    let encoded = serde_json::to_string(&dv).expect("serialize DataVersion");
    let decoded: DataVersion = serde_json::from_str(&encoded).expect("deserialize DataVersion");
    assert_eq!(decoded, dv);
}

#[test]
fn validate_sha256_hex_enforces_exact_length_and_lowercase() {
    let valid = "0123456789abcdef".repeat(4);
    assert_eq!(validate_sha256_hex(&valid), Ok(()));
    assert!(is_valid_sha256_hex(&valid));

    assert_eq!(
        validate_sha256_hex(&"a".repeat(63)),
        Err(DigestIdError::InvalidLength {
            expected: 64,
            actual: 63,
        })
    );
    assert_eq!(
        validate_sha256_hex(&"a".repeat(65)),
        Err(DigestIdError::InvalidLength {
            expected: 64,
            actual: 65,
        })
    );

    let mut upper = valid.clone();
    upper.replace_range(5..6, "A");
    assert_eq!(
        validate_sha256_hex(&upper),
        Err(DigestIdError::InvalidHexByte { index: 5 })
    );
    assert!(!is_valid_sha256_hex(&upper));

    let mut non_hex = valid;
    non_hex.replace_range(63..64, "g");
    assert_eq!(
        validate_sha256_hex(&non_hex),
        Err(DigestIdError::InvalidHexByte { index: 63 })
    );
    assert!(!is_valid_sha256_hex(&non_hex));

    assert!(
        DigestIdError::InvalidLength {
            expected: 64,
            actual: 10
        }
        .to_string()
        .contains("expected 64 bytes, got 10")
    );
    assert!(
        DigestIdError::InvalidHexByte { index: 7 }
            .to_string()
            .contains("index 7")
    );
}

#[test]
fn sha256_hex_roundtrip_traits_and_serde() {
    struct UnboundTag;

    let bytes = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d,
        0x1e, 0x0f,
    ];
    let from_bytes = Sha256Hex::<UnboundTag>::from_bytes(bytes);
    let expected = "000102030405060708090a0b0c0d0e0ff0e1d2c3b4a5968778695a4b3c2d1e0f";
    assert_eq!(from_bytes.as_str(), expected);
    assert_eq!(from_bytes.as_ref(), expected);
    assert_eq!(from_bytes.to_string(), expected);
    assert!(format!("{from_bytes:?}").contains(expected));

    let parsed: Sha256Hex<UnboundTag> = expected.parse().expect("FromStr");
    assert_eq!(parsed, from_bytes);
    let try_from = Sha256Hex::<UnboundTag>::try_from(expected.to_string()).expect("TryFrom");
    assert_eq!(try_from, from_bytes);

    let other = Sha256Hex::<UnboundTag>::parse("f".repeat(64)).expect("parse");
    assert!(from_bytes < other);

    let mut btree = BTreeSet::new();
    btree.insert(other.clone());
    btree.insert(from_bytes.clone());
    assert_eq!(btree.into_iter().next(), Some(from_bytes.clone()));

    let mut hash_set = HashSet::new();
    hash_set.insert(from_bytes.clone());
    assert!(hash_set.contains(&parsed));

    let json = serde_json::to_string(&from_bytes).expect("serialize");
    assert_eq!(json, format!("\"{expected}\""));
    let decoded: Sha256Hex<UnboundTag> = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, from_bytes);
    assert_eq!(decoded.into_inner(), expected);

    let invalid_upper = format!("\"{}\"", "A".repeat(64));
    assert!(serde_json::from_str::<Sha256Hex<UnboundTag>>(&invalid_upper).is_err());
    let invalid_short = format!("\"{}\"", "a".repeat(63));
    assert!(serde_json::from_str::<Sha256Hex<UnboundTag>>(&invalid_short).is_err());
}

#[test]
fn parse_freq_handles_all_canonical_frequencies_case_insensitively() {
    let cases = [
        ("1m", Frequency::M1),
        ("1M", Frequency::M1),
        ("5m", Frequency::M5),
        ("5M", Frequency::M5),
        ("15m", Frequency::M15),
        ("15M", Frequency::M15),
        ("30m", Frequency::M30),
        ("30M", Frequency::M30),
        ("1h", Frequency::H1),
        ("1H", Frequency::H1),
        ("8h", Frequency::H8),
        ("8H", Frequency::H8),
        ("1d", Frequency::D1),
        ("1D", Frequency::D1),
        ("1w", Frequency::W1),
        ("1W", Frequency::W1),
        ("1mn", Frequency::MN1),
        ("1MN", Frequency::MN1),
        ("1Mn", Frequency::MN1),
        ("1mN", Frequency::MN1),
        ("1q", Frequency::Q1),
        ("1Q", Frequency::Q1),
    ];

    for (raw, expected) in cases {
        assert_eq!(parse_freq(raw), Some(expected), "failed for {raw:?}");
    }
}

#[test]
fn parse_freq_rejects_unknown_inputs() {
    for raw in ["", "2d", "1y", "1s", "d1", "1d ", " 1d", "1month"] {
        assert_eq!(parse_freq(raw), None, "expected None for {raw:?}");
    }
}

#[test]
fn split_field_parses_case_insensitive_prefix_and_preserves_field_case() {
    assert_eq!(split_field("1D:Close"), (Some(Frequency::D1), "Close"));
    assert_eq!(split_field("1d:close"), (Some(Frequency::D1), "close"));
    assert_eq!(split_field("5M:close"), (Some(Frequency::M5), "close"));
    assert_eq!(
        split_field("1Q:total_assets"),
        (Some(Frequency::Q1), "total_assets")
    );
    assert_eq!(split_field("1MN:cpi"), (Some(Frequency::MN1), "cpi"));
    assert_eq!(
        split_field("1Mn:CPI_Index"),
        (Some(Frequency::MN1), "CPI_Index")
    );
    assert_eq!(split_field("15M:VWAP"), (Some(Frequency::M15), "VWAP"));
    assert_eq!(split_field("30M:High"), (Some(Frequency::M30), "High"));
    assert_eq!(split_field("1H:Volume"), (Some(Frequency::H1), "Volume"));
    assert_eq!(split_field("8h:close"), (Some(Frequency::H8), "close"));
    assert_eq!(split_field("8H:Funding"), (Some(Frequency::H8), "Funding"));
    assert_eq!(split_field("1W:Ret"), (Some(Frequency::W1), "Ret"));
    assert_eq!(split_field("1M:Tick"), (Some(Frequency::M1), "Tick"));
}

#[test]
fn split_field_unknown_prefix_returns_none_and_original() {
    assert_eq!(split_field("2d:close"), (None, "2d:close"));
    assert_eq!(split_field("1y:close"), (None, "1y:close"));
    assert_eq!(split_field(":close"), (None, ":close"));
    assert_eq!(split_field("1D :Close"), (None, "1D :Close"));
}

#[test]
fn split_field_without_prefix_returns_none_and_original() {
    assert_eq!(split_field("close"), (None, "close"));
    assert_eq!(split_field("Close"), (None, "Close"));
    assert_eq!(split_field(""), (None, ""));
}

#[test]
fn field_name_accessors_prefix_validation_and_serde() {
    let bare = FieldName::new("close");
    assert_eq!(bare.as_str(), "close");
    assert!(bare.has_valid_prefix());
    assert!(bare.allocated_bytes() >= 5);

    let prefixed = FieldName::new("5m:close");
    assert!(prefixed.has_valid_prefix());
    assert!(FieldName::new("1D:Close").has_valid_prefix());
    assert!(!FieldName::new("9m:close").has_valid_prefix());
    assert!(!FieldName::new(":close").has_valid_prefix());

    let encoded = serde_json::to_string(&prefixed).expect("serialize FieldName");
    assert_eq!(encoded, "\"5m:close\"");
    let decoded: FieldName = serde_json::from_str(&encoded).expect("deserialize FieldName");
    assert_eq!(decoded, prefixed);
}

#[test]
fn stable_category_hash_i64_is_const_52bit_positive_and_fnv1a_exact() {
    const EMPTY: i64 = stable_category_hash_i64("");
    // FNV-1a offset basis masked to 52 bits: 0xcbf2_9ce4_8422_2325 & ((1 << 52) - 1)
    assert_eq!(EMPTY, 0x0002_9ce4_8422_2325_i64);

    for label in ["", "1W", "1M", "1Q", "ABC", "000001.SZ", "电子", "银行"] {
        let h = stable_category_hash_i64(label);
        assert!(
            h >= 1 && h < (1i64 << 52),
            "out of 52-bit range for {label}"
        );
        assert_eq!((h as f64).round() as i64, h, "f64 round-trip for {label}");
    }
    assert_ne!(
        stable_category_hash_i64("1W"),
        stable_category_hash_i64("1M")
    );
}
