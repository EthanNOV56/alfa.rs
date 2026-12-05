use std::collections::BTreeMap;
use std::io::Write;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::canonical_json::{
    CanonicalJsonError, Sha256Sink, canonical_json_exact_len, canonical_json_to_vec,
    canonical_json_to_vec_bounded, canonical_json_write_to,
};
use super::json::{JsonError, JsonLimits, deserialize_json_bounded, parse_json_bounded};
use super::wire::{
    WireError, canonical_wire, canonical_wire_bounded, canonical_wire_len, decode_canonical_wire,
    decode_canonical_wire_bounded,
};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct SampleRecord {
    zeta: Vec<u64>,
    alpha: String,
    flag: bool,
    ratio: f64,
    note: Option<String>,
}

#[test]
fn canonical_json_counts_writes_bounds_and_hashes_identically() {
    #[derive(Serialize)]
    struct CanonicalProbe<'a> {
        format: &'a str,
        members: BTreeMap<&'a str, u8>,
    }

    let value = CanonicalProbe {
        format: "research",
        members: BTreeMap::from([("b", 2), ("a", 1)]),
    };
    let expected = br#"{"format":"research","members":{"a":1,"b":2}}"#;

    assert_eq!(
        canonical_json_exact_len(&value).expect("count JSON"),
        expected.len()
    );

    let mut output = [0u8; 64];
    let written = canonical_json_write_to(&value, &mut output).expect("write JSON");
    assert_eq!(&output[..written], expected);
    assert!(matches!(
        canonical_json_write_to(&value, &mut output[..expected.len() - 1]),
        Err(CanonicalJsonError::OutputTooSmall { .. })
    ));

    assert_eq!(canonical_json_to_vec(&value).expect("owned JSON"), expected);
    assert!(matches!(
        canonical_json_to_vec_bounded(&value, expected.len() - 1),
        Err(CanonicalJsonError::SizeLimit { .. })
    ));

    let expected_sha: [u8; 32] = Sha256::digest(expected).into();
    let mut sha_sink = Sha256Sink::new();
    sha_sink.write_all(expected).expect("raw SHA sink");
    assert_eq!(sha_sink.finish(), (expected.len() as u64, expected_sha));
}

#[test]
fn bounded_json_enforces_size_depth_duplicate_keys_and_trailing_bytes() {
    let limits = JsonLimits::new(1_024, 4);

    let parsed = parse_json_bounded(br#"{"z":[true,null,-1.25e2],"a":"x\uD83D\uDE00"}"#, limits)
        .expect("valid JSON");
    assert_eq!(parsed["a"], "x😀");
    assert_eq!(parsed["z"][0], true);
    assert_eq!(parsed["z"][2], -125.0);

    let decoded: SampleRecord = deserialize_json_bounded(
        br#"{"zeta":[1,2],"alpha":"ok","flag":true,"ratio":1.5,"note":null}"#,
        limits,
    )
    .expect("typed JSON");
    assert_eq!(decoded.alpha, "ok");
    assert_eq!(decoded.zeta, [1, 2]);

    assert!(matches!(
        parse_json_bounded(br#"{"a":1,"a":2}"#, limits),
        Err(JsonError::DuplicateKey { key }) if key == "a"
    ));
    assert!(matches!(
        parse_json_bounded(br#"{"outer":{"k":1,"k":2}}"#, limits),
        Err(JsonError::DuplicateKey { key }) if key == "k"
    ));
    assert!(matches!(
        parse_json_bounded(br#"[[0]]"#, JsonLimits::new(64, 1)),
        Err(JsonError::DepthLimitExceeded { limit: 1 })
    ));
    assert!(parse_json_bounded(br#"[0]"#, JsonLimits::new(64, 1)).is_ok());
    assert!(matches!(
        parse_json_bounded(br#"{"a":1}"#, JsonLimits::new(4, 4)),
        Err(JsonError::InputTooLarge {
            actual: 7,
            limit: 4
        })
    ));
    assert!(matches!(
        parse_json_bounded(br#"{"a":1} trailing"#, limits),
        Err(JsonError::InvalidJson(_))
    ));
}

#[test]
fn canonical_wire_preserves_exact_tags_sorted_keys_and_round_trip() {
    let sample = SampleRecord {
        zeta: vec![7, 8],
        alpha: "ok".into(),
        flag: true,
        ratio: 1.5,
        note: None,
    };

    let len = canonical_wire_len(&sample).expect("wire len");
    let bytes = canonical_wire(&sample).expect("wire encode");
    assert_eq!(bytes.len(), len);
    assert_eq!(
        canonical_wire_bounded(&sample, len).expect("exact cap"),
        bytes
    );
    assert_eq!(
        canonical_wire_bounded(&sample, len - 1),
        Err(WireError::SizeLimit)
    );

    // Verify exact tag/big-endian layout for a minimal object {"a":1_u64,"b":false}.
    let minimal = BTreeMap::from([
        ("b", serde_json::json!(false)),
        ("a", serde_json::json!(1u64)),
    ]);
    let raw = canonical_wire(&minimal).expect("minimal wire");
    let mut expected = Vec::new();
    expected.push(8); // object tag
    expected.extend_from_slice(&2u64.to_be_bytes());
    expected.extend_from_slice(&1u64.to_be_bytes());
    expected.extend_from_slice(b"a");
    expected.push(4); // u64 tag
    expected.extend_from_slice(&1u64.to_be_bytes());
    expected.extend_from_slice(&1u64.to_be_bytes());
    expected.extend_from_slice(b"b");
    expected.push(1); // false tag
    assert_eq!(raw, expected);

    let decoded: SampleRecord = decode_canonical_wire(&bytes).expect("wire decode");
    assert_eq!(decoded, sample);
    assert_eq!(
        decode_canonical_wire_bounded::<SampleRecord>(&bytes, bytes.len() - 1),
        Err(WireError::SizeLimit)
    );

    // Unsorted keys ("b" before "a") must be rejected as NonCanonical.
    let mut unsorted = Vec::new();
    unsorted.push(8);
    unsorted.extend_from_slice(&2u64.to_be_bytes());
    unsorted.extend_from_slice(&1u64.to_be_bytes());
    unsorted.extend_from_slice(b"b");
    unsorted.push(1);
    unsorted.extend_from_slice(&1u64.to_be_bytes());
    unsorted.extend_from_slice(b"a");
    unsorted.push(4);
    unsorted.extend_from_slice(&1u64.to_be_bytes());
    assert_eq!(
        decode_canonical_wire::<BTreeMap<String, serde_json::Value>>(&unsorted),
        Err(WireError::NonCanonical)
    );

    // Non-finite floats must be rejected.
    assert_eq!(canonical_wire(&f64::NAN), Err(WireError::InvalidInput));
    assert_eq!(canonical_wire(&f64::INFINITY), Err(WireError::InvalidInput));
}
