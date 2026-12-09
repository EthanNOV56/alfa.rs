//! Reviewed public termination decisions; no settlement or tradability authority.
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::OnceLock;

use chrono::{Datelike, FixedOffset, NaiveDate, TimeZone};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::legacy::execution::account_market::{hash_owner, read_regular_nofollow};
use crate::{AssembledDataEnv, DataError};
use alfars_core::time::{Date, ResearchCutoff, Timestamp, VisibilityCtx};

const SCHEMA: &str = "termination-notice-snapshot.v1";
const FORMAT: &str = "alfars-cn-termination-notices-v1";
const HEADER: &[&str] = &[
    "event_id",
    "symbol",
    "published_on",
    "source_url",
    "source_pages",
];

fn invalid(reason: impl std::fmt::Display) -> DataError {
    DataError::Internal {
        reason: format!("termination notice: {reason}"),
    }
}

fn resource() -> DataError {
    DataError::ResourceLimit {
        detail: "termination notice exceeds allocation grant".into(),
    }
}

fn boundary(date: Date) -> Result<Timestamp, DataError> {
    let naive = chrono::NaiveDate::try_from(date)
        .map_err(|_| invalid("civil date outside supported range"))?;
    if chrono::Datelike::year(&naive) > 9999 {
        return Err(invalid("civil date outside supported range"));
    }
    let next = naive
        .succ_opt()
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .ok_or_else(|| invalid("publication date overflow"))?;
    let at = FixedOffset::east_opt(8 * 3600)
        .expect("Shanghai")
        .from_local_datetime(&next)
        .single()
        .ok_or_else(|| invalid("publication time"))?;
    Ok(Timestamp::from_micros(
        u64::try_from(at.timestamp_micros()).map_err(|_| invalid("publication precedes epoch"))?,
    ))
}

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_https_citation_url(raw: &str) -> bool {
    if raw.len() > 4096 || raw.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return false;
    }
    let Some(rest) = raw.strip_prefix("https://") else {
        return false;
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some(end) = after_bracket.find(']') else {
            return false;
        };
        let host = &after_bracket[..end];
        let tail = &after_bracket[end + 1..];
        let port = match tail.strip_prefix(':') {
            Some(p) => Some(p),
            None if tail.is_empty() => None,
            None => return false,
        };
        (host, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':'))
    {
        return false;
    }
    if let Some(p) = port
        && (p.is_empty() || p.parse::<u16>().is_err())
    {
        return false;
    }
    true
}

fn bounded_text<'de, D: serde::Deserializer<'de>, const N: usize>(
    d: D,
) -> Result<String, D::Error> {
    struct Text<const N: usize>;
    impl<const N: usize> serde::de::Visitor<'_> for Text<N> {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "at most {N} bytes")
        }
        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<String, E> {
            if value.len() > N {
                return Err(E::custom("termination field exceeds bound"));
            }
            let mut out = String::new();
            out.try_reserve_exact(value.len()).map_err(E::custom)?;
            out.push_str(value);
            Ok(out)
        }
        fn visit_string<E: serde::de::Error>(self, value: String) -> Result<String, E> {
            self.visit_str(&value)
        }
    }
    d.deserialize_str(Text::<N>)
}

fn bounded_notices<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<TerminationNotice>, D::Error> {
    struct Notices;
    impl<'de> serde::de::Visitor<'de> for Notices {
        type Value = Vec<TerminationNotice>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded termination notices")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            use serde::de::Error;
            if seq.size_hint().is_some_and(|n| n > 8192) {
                return Err(A::Error::custom("too many notices"));
            }
            let mut out = Vec::new();
            let mut bytes = 0usize;
            while let Some(row) = seq.next_element::<TerminationNotice>()? {
                bytes += std::mem::size_of::<TerminationNotice>()
                    + row.event_id.capacity()
                    + row.symbol.capacity()
                    + row.source_url.capacity()
                    + row.source_pages.capacity()
                    + 128;
                if out.len() == 8192 || bytes > 8 * 1024 * 1024 {
                    return Err(A::Error::custom("notice owner exceeds bound"));
                }
                out.try_reserve_exact(1).map_err(A::Error::custom)?;
                out.push(row);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Notices)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminationNotice {
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    event_id: String,
    #[serde(deserialize_with = "bounded_text::<_, 9>")]
    symbol: String,
    published_on: Date,
    visible_from: Timestamp,
    #[serde(deserialize_with = "bounded_text::<_, 4096>")]
    source_url: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    source_pages: String,
}

impl TerminationNotice {
    pub fn event_id(&self) -> &str {
        &self.event_id
    }
    pub fn symbol(&self) -> &str {
        &self.symbol
    }
    pub fn published_on(&self) -> Date {
        self.published_on
    }
    pub fn visible_from(&self) -> Timestamp {
        self.visible_from
    }
    pub fn source_url(&self) -> &str {
        &self.source_url
    }
    pub fn source_pages(&self) -> &str {
        &self.source_pages
    }
}

/// A deserialized owner must pass validate before historical lookups.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminationNoticeSnapshot {
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    schema: String,
    #[serde(deserialize_with = "bounded_text::<_, 128>")]
    catalog: String,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    csv_digest: String,
    run_cutoff: Timestamp,
    #[serde(deserialize_with = "bounded_notices")]
    notices: Vec<TerminationNotice>,
    #[serde(deserialize_with = "bounded_text::<_, 64>")]
    fingerprint: String,
    // Derived lookup only, never serialized authority. Admission accounts for it.
    #[serde(skip)]
    symbol_index: OnceLock<Vec<usize>>,
}

impl TerminationNoticeSnapshot {
    fn computed_fingerprint(&self) -> Result<String, DataError> {
        hash_owner(
            SCHEMA,
            &(
                &self.schema,
                &self.catalog,
                &self.csv_digest,
                self.run_cutoff,
                &self.notices,
            ),
        )
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.schema != SCHEMA
            || self.catalog.trim().is_empty()
            || self.catalog.len() > 128
            || !digest(&self.csv_digest)
            || self.run_cutoff.micros() == 0
        {
            return Err(invalid("invalid snapshot declaration"));
        }
        let aggregate = self
            .notices
            .iter()
            .try_fold(0usize, |total, row| {
                total.checked_add(
                    std::mem::size_of::<TerminationNotice>()
                        + row.event_id.capacity()
                        + row.symbol.capacity()
                        + row.source_url.capacity()
                        + row.source_pages.capacity()
                        + 128,
                )
            })
            .ok_or_else(resource)?;
        if self.notices.len() > 8192 || aggregate > 8 * 1024 * 1024 {
            return Err(resource());
        }
        let mut symbols = BTreeSet::new();
        for (i, n) in self.notices.iter().enumerate() {
            let valid_symbol = n.symbol.len() == 9
                && n.symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
                && ((n.symbol.starts_with('6') && n.symbol.ends_with(".SH"))
                    || ((n.symbol.starts_with('0') || n.symbol.starts_with('3'))
                        && n.symbol.ends_with(".SZ")));
            if n.source_url.len() > 4096 {
                return Err(invalid("citation exceeds bound"));
            }
            if n.event_id.is_empty()
                || n.event_id.len() > 128
                || !n
                    .event_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                || (i > 0 && self.notices[i - 1].event_id >= n.event_id)
                || !valid_symbol
                || !symbols.insert(&n.symbol)
                || n.visible_from != boundary(n.published_on)?
                || n.visible_from > self.run_cutoff
                || !is_valid_https_citation_url(&n.source_url)
                || n.source_pages.trim().is_empty()
                || n.source_pages.len() > 128
            {
                return Err(invalid("invalid decision, publication or citation"));
            }
        }
        if self.fingerprint != self.computed_fingerprint()? {
            return Err(invalid("snapshot fingerprint mismatch"));
        }
        self.symbol_index.get_or_init(|| {
            let mut indices: Vec<_> = (0..self.notices.len()).collect();
            indices.sort_unstable_by(|&a, &b| self.notices[a].symbol.cmp(&self.notices[b].symbol));
            indices
        });
        Ok(())
    }

    pub fn blocks(&self, symbol: &str, decision_at: Timestamp) -> Result<bool, DataError> {
        if decision_at > self.run_cutoff {
            return Err(invalid("decision exceeds source cutoff"));
        }
        let index = self
            .symbol_index
            .get()
            .ok_or_else(|| invalid("snapshot requires validation"))?;
        Ok(index
            .binary_search_by(|&i| self.notices[i].symbol.as_str().cmp(symbol))
            .ok()
            .is_some_and(|j| self.notices[index[j]].visible_from <= decision_at))
    }
    pub fn catalog(&self) -> &str {
        &self.catalog
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn run_cutoff(&self) -> Timestamp {
        self.run_cutoff
    }
    pub fn notices(&self) -> &[TerminationNotice] {
        &self.notices
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        65536
            + std::mem::size_of::<Self>()
            + self.schema.capacity()
            + self.catalog.capacity()
            + self.csv_digest.capacity()
            + self.fingerprint.capacity()
            + self.notices.capacity() * std::mem::size_of::<TerminationNotice>()
            + self.notices.len() * 128
            + self
                .notices
                .iter()
                .map(|n| {
                    n.event_id.capacity()
                        + n.symbol.capacity()
                        + n.source_url.capacity()
                        + n.source_pages.capacity()
                })
                .sum::<usize>()
    }
}

impl alfars_contracts::market::data_views::TerminationNoticeView for TerminationNoticeSnapshot {
    fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes()
    }

    fn validate(&self) -> Result<(), alfars_contracts::market::data_views::DataViewError> {
        self.validate()
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }

    fn blocks(
        &self,
        symbol: &str,
        decision_at: Timestamp,
    ) -> Result<bool, alfars_contracts::market::data_views::DataViewError> {
        self.blocks(symbol, decision_at)
            .map_err(|e| alfars_contracts::market::data_views::DataViewError::new(e.to_string()))
    }
}

pub(super) trait TerminationNoticeEnvImpl {
    fn termination_notice_snapshot_impl(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        budget: usize,
    ) -> Result<TerminationNoticeSnapshot, DataError>;
}

impl TerminationNoticeEnvImpl for AssembledDataEnv {
    fn termination_notice_snapshot_impl(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        budget: usize,
    ) -> Result<TerminationNoticeSnapshot, DataError> {
        let run_cutoff = match visibility {
            VisibilityCtx::Research(ctx) => match ctx.cutoff() {
                ResearchCutoff::Instant(t) if t.micros() > 0 => t,
                _ => return Err(invalid("exact instant Research cutoff required")),
            },
            _ => return Err(invalid("Research visibility required")),
        };
        let binding = self
            .rule_catalogs
            .get(catalog)
            .ok_or_else(|| invalid("unregistered catalog"))?;
        if binding.format != FORMAT || !binding.documents.is_empty() {
            return Err(invalid("citation catalog format or custody mismatch"));
        }
        let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(binding)
            .map_err(|_| resource())?
            .checked_mul(8)
            .and_then(|n| n.checked_add(65536))
            .ok_or_else(resource)?;
        let grant = budget.checked_sub(metadata).ok_or_else(resource)?;
        let bytes =
            read_regular_nofollow(Path::new(&binding.root), &binding.relative_path, grant / 16)?;
        let rows = bytes
            .iter()
            .filter(|&&b| b == b'\n')
            .count()
            .checked_add(1)
            .ok_or_else(resource)?;
        let bound = rows
            .checked_mul(2048)
            .and_then(|n| bytes.len().checked_mul(16).and_then(|b| n.checked_add(b)))
            .ok_or_else(resource)?;
        if bound > grant {
            return Err(resource());
        }
        let mut reader = csv::ReaderBuilder::new().from_reader(bytes.as_slice());
        if reader
            .headers()
            .map_err(invalid)?
            .iter()
            .ne(HEADER.iter().copied())
        {
            return Err(invalid("CSV columns differ"));
        }
        let mut notices = Vec::new();
        for row in reader.records() {
            let row = row.map_err(invalid)?;
            if notices.len() >= 8192
                || row
                    .iter()
                    .zip([128, 9, 8, 4096, 128])
                    .any(|(v, n)| v.len() > n)
            {
                return Err(invalid("catalog row exceeds bound"));
            }
            let date = &row[2];
            if date.len() != 8 || !date.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("expected YYYYMMDD"));
            }
            let date = NaiveDate::parse_from_str(date, "%Y%m%d").map_err(invalid)?;
            if date.year() < 1970 {
                return Err(invalid("publication precedes epoch"));
            }
            let published_on = Date::from_civil(date.year(), date.month() as u8, date.day() as u8)
                .ok_or_else(|| invalid("publication date"))?;
            notices.push(TerminationNotice {
                event_id: row[0].into(),
                symbol: row[1].into(),
                published_on,
                visible_from: boundary(published_on)?,
                source_url: row[3].into(),
                source_pages: row[4].into(),
            });
        }
        let mut owner = TerminationNoticeSnapshot {
            schema: SCHEMA.into(),
            catalog: catalog.into(),
            csv_digest: format!("{:x}", Sha256::digest(&bytes)),
            run_cutoff,
            notices,
            fingerprint: String::new(),
            symbol_index: OnceLock::new(),
        };
        owner.fingerprint = owner.computed_fingerprint()?;
        owner.validate()?;
        if owner.estimated_allocation_bytes() > budget {
            return Err(resource());
        }
        Ok(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::ResearchCtx;

    fn fixture() -> (AssembledDataEnv, VisibilityCtx) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            ".artifacts/verification/security-code-history/termination-notices-short-window.toml",
        );
        let env = crate::assemble(&crate::load_config(path).unwrap()).unwrap();
        let visibility = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Instant(Timestamp::from_civil_utc(2026, 10, 8, 0, 0, 0, 0).unwrap()),
            0,
        ));
        (env, visibility)
    }

    #[test]
    #[ignore = "requires independently admitted six official termination disclosures"]
    fn termination_notice_source_real() {
        let (env, visibility) = fixture();
        let source = env
            .termination_notice_snapshot("cn_termination_short_v1", &visibility, 2 * 1024 * 1024)
            .unwrap();
        assert_eq!(source.notices().len(), 6);
        let bytes = serde_json::to_vec(&source).unwrap();
        let reopened: TerminationNoticeSnapshot = serde_json::from_slice(&bytes).unwrap();
        assert!(reopened.blocks("002477.SZ", source.run_cutoff()).is_err());
        reopened.validate().unwrap();
        assert_eq!(source.fingerprint(), reopened.fingerprint());
        let mut value = serde_json::to_value(&source).unwrap();
        value["notices"][0]["visible_from"] = serde_json::json!(0);
        let corrupt: TerminationNoticeSnapshot = serde_json::from_value(value).unwrap();
        assert!(corrupt.validate().is_err());
        let mut value = serde_json::to_value(&source).unwrap();
        let excessive = source.notices()[0].source_url().repeat(4097);
        value["notices"][0]["source_url"] = serde_json::json!(excessive);
        assert!(
            serde_json::from_slice::<TerminationNoticeSnapshot>(
                &serde_json::to_vec(&value).unwrap()
            )
            .is_err()
        );
        assert!(serde_json::from_value::<TerminationNoticeSnapshot>(value).is_err());
        let mut value = serde_json::to_value(&source).unwrap();
        let mut spare = String::with_capacity(1024 * 1024);
        spare.push_str(source.catalog());
        value["catalog"] = serde_json::Value::String(spare);
        let compact: TerminationNoticeSnapshot = serde_json::from_value(value).unwrap();
        assert!(compact.catalog.capacity() < 1024);
        compact.validate().unwrap();
        let binding = &env.rule_catalogs["cn_termination_short_v1"];
        let csv = std::fs::read(Path::new(&binding.root).join(&binding.relative_path)).unwrap();
        let exact = alfars_core::codec::canonical_json::canonical_json_exact_len(binding).unwrap()
            * 8
            + 65536
            + csv.len() * 16
            + (csv.iter().filter(|&&b| b == b'\n').count() + 1) * 2048;
        assert!(
            env.termination_notice_snapshot("cn_termination_short_v1", &visibility, exact)
                .is_ok()
        );
        assert!(
            env.termination_notice_snapshot("cn_termination_short_v1", &visibility, exact - 1)
                .is_err()
        );
    }

    #[test]
    #[ignore = "official publication-day correctness anchors from independently admitted disclosures"]
    fn termination_notice_visibility_real() {
        let (env, visibility) = fixture();
        let source = env
            .termination_notice_snapshot("cn_termination_short_v1", &visibility, 2 * 1024 * 1024)
            .unwrap();
        for (symbol, month, day) in [
            ("000018.SZ", 11, 17),
            ("002018.SZ", 9, 6),
            ("002143.SZ", 10, 12),
            ("002477.SZ", 9, 4),
            ("002680.SZ", 10, 10),
            ("600747.SH", 10, 19),
        ] {
            let boundary = Timestamp::from_civil_utc(2019, month, day - 1, 16, 0, 0, 0).unwrap();
            assert!(
                !source
                    .blocks(symbol, Timestamp::from_micros(boundary.micros() - 1))
                    .unwrap()
            );
            assert!(source.blocks(symbol, boundary).unwrap());
            assert!(source.blocks(symbol, source.run_cutoff()).unwrap());
            assert!(
                source
                    .blocks(
                        symbol,
                        Timestamp::from_micros(source.run_cutoff().micros() + 1)
                    )
                    .is_err()
            );
        }
        // Friday publication for 002143: visible Saturday, usable Monday morning.
        assert!(
            source
                .blocks(
                    "002143.SZ",
                    Timestamp::from_civil_utc(2019, 10, 14, 1, 0, 0, 0).unwrap()
                )
                .unwrap()
        );
    }
}
