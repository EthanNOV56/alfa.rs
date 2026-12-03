//! Official public A-share conversion terms. These are reference facts, not
//! cash recoveries, executable prices, account postings or tradability rules.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use chrono::{FixedOffset, NaiveDate, TimeZone};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::account_market::{hash_owner, read_regular_nofollow};
use super::{AssembledDataEnv, DataError};
use alfars_core::temporal::{Date, ResearchCutoff, Timestamp, VisibilityCtx};

const FORMAT: &str = "alfars-cn-share-exchange-v1";
const SCHEMA: &str = "share-exchange-snapshot.v1";
const FORMAT_V2: &str = "alfars-cn-share-exchange-v2";
const SCHEMA_V2: &str = "share-exchange-snapshot.v2";
const HEADER_V2: &[&str] = &[
    "event_id",
    "predecessor",
    "successor",
    "ratio_mantissa",
    "ratio_scale",
    "ratio_denominator",
    "announced_on",
    "conversion_after_close",
    "rights_from",
    "available_from",
    "availability_announced_on",
    "availability_is_scheduled",
    "source_urls",
    "availability_source_urls",
];
const HEADER: &[&str] = &[
    "event_id",
    "revision",
    "supersedes_revision",
    "predecessor",
    "successor",
    "ratio_mantissa",
    "ratio_scale",
    "announced_on",
    "conversion_after_close",
    "available_from",
    "source_url",
    "source_sha256",
    "source_pages",
];

fn invalid(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("share exchange: {}", reason.into()),
    }
}

fn resource() -> DataError {
    DataError::ResourceLimit {
        detail: "share exchange source exceeds allocation grant".into(),
    }
}

/// Exact official terms for ordinary public A-share holders. Account-level
/// fractional allocation, encumbrances, B shares and cash elections are excluded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangeTerms {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub event_id: String,
    pub revision: u32,
    pub supersedes_revision: Option<u32>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub predecessor: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub successor: String,
    pub ratio_mantissa: u64,
    pub ratio_scale: u32,
    pub announced_on: Date,
    pub visible_from: Timestamp,
    pub conversion_after_close: Option<Date>,
    pub available_from: Option<Date>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub source_url: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub source_sha256: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub source_pages: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rights_from: Option<Date>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio_denominator: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub availability_is_scheduled: bool,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "alfars_core::resource::deserialize_vec_string"
    )]
    pub supporting_source_urls: Vec<String>,
}

impl ShareExchangeTerms {
    pub fn recognition_date(&self) -> Date {
        self.conversion_after_close
            .or(self.rights_from)
            .expect("validated recognition date")
    }

    pub fn ratio(&self) -> f64 {
        self.ratio_mantissa as f64
            / 10f64.powi(self.ratio_scale as i32)
            / self.ratio_denominator.unwrap_or(1) as f64
    }
}

/// Immutable, reopenable source facts. Decode must be followed by integrity
/// validation. V1 acquisition verifies original document bytes; V2 retains
/// reviewed table facts and citations without document custody.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangeSnapshot {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    schema: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    catalog: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    csv_digest: String,
    run_cutoff: Timestamp,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string_pair")]
    documents: Vec<(String, String)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    terms: Vec<ShareExchangeTerms>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    fingerprint: String,
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_a_share(value: &str) -> bool {
    value.len() == 9
        && value.as_bytes()[..6].iter().all(u8::is_ascii_digit)
        && ((value.starts_with('6') && value.ends_with(".SH"))
            || ((value.starts_with('0') || value.starts_with('3')) && value.ends_with(".SZ")))
}

fn civil(date: Date) -> Result<NaiveDate, DataError> {
    // Date's wire is an integer; check before its infallible as_naive accessor.
    if date > Date::from_civil(9999, 12, 31).expect("calendar upper boundary") {
        return Err(invalid("civil date outside supported range"));
    }
    Ok(date.as_naive())
}

fn publication_boundary(date: Date) -> Result<Timestamp, DataError> {
    let midnight = civil(date)?
        .succ_opt()
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .ok_or_else(|| invalid("publication date overflow"))?;
    let instant = FixedOffset::east_opt(8 * 3600)
        .expect("CST")
        .from_local_datetime(&midnight)
        .single()
        .ok_or_else(|| invalid("publication time is ambiguous"))?;
    let micros = u64::try_from(instant.timestamp_micros())
        .map_err(|_| invalid("publication time precedes epoch"))?;
    Ok(Timestamp::from_micros(micros))
}

fn parse_date(value: &str) -> Result<Date, DataError> {
    if value.len() != 8 || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid("expected YYYYMMDD civil date"));
    }
    let parsed =
        NaiveDate::parse_from_str(value, "%Y%m%d").map_err(|_| invalid("invalid civil date"))?;
    use chrono::Datelike;
    if parsed.year() < 1970 {
        return Err(invalid("civil date precedes epoch"));
    }
    Date::from_civil(parsed.year(), parsed.month() as u8, parsed.day() as u8)
        .ok_or_else(|| invalid("invalid civil date"))
}

fn validate_terms(
    terms: &[ShareExchangeTerms],
    documents: &[(String, String)],
) -> Result<(), DataError> {
    validate_terms_version(terms, documents, false)
}

fn validate_terms_version(
    terms: &[ShareExchangeTerms],
    documents: &[(String, String)],
    staged: bool,
) -> Result<(), DataError> {
    let mut predecessors = BTreeMap::new();
    let mut previous: Option<&ShareExchangeTerms> = None;
    for term in terms {
        let recognition = match (term.conversion_after_close, term.rights_from) {
            (Some(date), None) | (None, Some(date)) => date,
            _ => return Err(invalid("exactly one recognition date required")),
        };
        let pages_valid = !term.source_pages.is_empty()
            && term.source_pages.len() <= 128
            && term.source_pages.split(';').all(|page| {
                page.parse::<u32>()
                    .is_ok_and(|n| n > 0 && n.to_string() == page)
            });
        if term.event_id.is_empty()
            || term.event_id.len() > 128
            || !term
                .event_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            || !is_a_share(&term.predecessor)
            || !is_a_share(&term.successor)
            || term.predecessor == term.successor
            || term.ratio_mantissa == 0
            || term.ratio_scale > 9
            || term.visible_from != publication_boundary(term.announced_on)?
            || (term.revision == 0 && term.announced_on >= recognition)
            || term.available_from.is_some_and(|date| date <= recognition)
            || term.ratio_denominator == Some(0)
        {
            return Err(invalid("invalid terms or document authority"));
        }
        civil(recognition)?;
        if let Some(date) = term.available_from {
            civil(date)?;
        }
        if staged {
            let urls = std::iter::once(&term.source_url)
                .chain(&term.supporting_source_urls)
                .collect::<Vec<_>>();
            if !documents.is_empty()
                || !term.source_sha256.is_empty()
                || !term.source_pages.is_empty()
                || urls.len() > 16
                || urls.iter().any(|url| !valid_url(url))
                || urls.iter().collect::<BTreeSet<_>>().len() != urls.len()
                || (term.availability_is_scheduled && term.available_from.is_none())
            {
                return Err(invalid("invalid staged source references or qualification"));
            }
        } else if term.rights_from.is_some()
            || term.ratio_denominator.is_some()
            || term.availability_is_scheduled
            || !term.supporting_source_urls.is_empty()
            || term.available_from.is_none()
            || !pages_valid
            || !documents
                .iter()
                .any(|(url, hash)| url == &term.source_url && hash == &term.source_sha256)
        {
            return Err(invalid("invalid V1 document authority or terms"));
        }
        if predecessors
            .insert(&term.predecessor, &term.event_id)
            .is_some_and(|id| id != &term.event_id)
        {
            return Err(invalid("predecessor belongs to multiple events"));
        }
        if let Some(prior) = previous {
            if (&prior.event_id, prior.revision) >= (&term.event_id, term.revision) {
                return Err(invalid("unordered or duplicate event revision"));
            }
            if prior.event_id == term.event_id {
                if prior.revision.checked_add(1) != Some(term.revision)
                    || term.supersedes_revision != Some(prior.revision)
                    || term.predecessor != prior.predecessor
                    || term.visible_from <= prior.visible_from
                {
                    return Err(invalid("broken or same-time revision chain"));
                }
                if staged
                    && (term.revision != 1
                        || prior.available_from.is_some()
                        || term.available_from.is_none()
                        || term.successor != prior.successor
                        || term.ratio_mantissa != prior.ratio_mantissa
                        || term.ratio_scale != prior.ratio_scale
                        || term.ratio_denominator != prior.ratio_denominator
                        || term.conversion_after_close != prior.conversion_after_close
                        || term.rights_from != prior.rights_from)
                {
                    return Err(invalid("staged revision must only add availability"));
                }
            } else if term.revision != 0 || term.supersedes_revision.is_some() {
                return Err(invalid("event must start at revision zero"));
            }
        } else if term.revision != 0 || term.supersedes_revision.is_some() {
            return Err(invalid("event must start at revision zero"));
        }
        previous = Some(term);
    }
    Ok(())
}

impl ShareExchangeSnapshot {
    fn computed_fingerprint(&self) -> Result<String, DataError> {
        hash_owner(
            &self.schema,
            &(
                &self.schema,
                &self.catalog,
                &self.csv_digest,
                self.run_cutoff,
                &self.documents,
                &self.terms,
            ),
        )
    }

    pub fn validate_integrity(&self) -> Result<(), DataError> {
        if !matches!(self.schema.as_str(), SCHEMA | SCHEMA_V2)
            || self.catalog.trim().is_empty()
            || self.catalog.len() > 128
            || !is_digest(&self.csv_digest)
            || self.run_cutoff.micros() == 0
            || (self.schema == SCHEMA && self.documents.is_empty())
            || (self.schema == SCHEMA_V2 && !self.documents.is_empty())
            || self.documents.iter().any(|(url, hash)| {
                !url.starts_with("https://") || url.len() > 4096 || !is_digest(hash)
            })
            || self.documents.windows(2).any(|pair| pair[0].0 >= pair[1].0)
            || self.terms.iter().any(|t| t.visible_from > self.run_cutoff)
        {
            return Err(invalid("invalid snapshot declaration"));
        }
        if self.schema == SCHEMA {
            validate_terms(&self.terms, &self.documents)?;
        } else {
            validate_terms_version(&self.terms, &self.documents, true)?;
        }
        if self.fingerprint != self.computed_fingerprint()? {
            return Err(invalid("snapshot fingerprint mismatch"));
        }
        Ok(())
    }

    pub fn terms_at(
        &self,
        event_id: &str,
        decision_cutoff: Timestamp,
    ) -> Result<Option<&ShareExchangeTerms>, DataError> {
        self.validate_integrity()?;
        if decision_cutoff > self.run_cutoff {
            return Err(invalid("decision cutoff exceeds snapshot cutoff"));
        }
        Ok(self
            .terms
            .iter()
            .rev()
            .find(|t| t.event_id == event_id && t.visible_from <= decision_cutoff))
    }

    /// All retained revisions for inspection, not a historical decision view.
    pub fn terms(&self) -> &[ShareExchangeTerms] {
        &self.terms
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn run_cutoff(&self) -> Timestamp {
        self.run_cutoff
    }

    pub fn schema_version(&self) -> u32 {
        if self.schema == SCHEMA { 1 } else { 2 }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CsvTerms {
    event_id: String,
    revision: u32,
    supersedes_revision: Option<u32>,
    predecessor: String,
    successor: String,
    ratio_mantissa: u64,
    ratio_scale: u32,
    announced_on: String,
    conversion_after_close: String,
    available_from: String,
    source_url: String,
    source_sha256: String,
    source_pages: String,
}

fn parse_terms(bytes: &[u8]) -> Result<Vec<ShareExchangeTerms>, DataError> {
    let mut reader = csv::Reader::from_reader(bytes);
    if reader
        .headers()
        .map_err(|e| invalid(format!("CSV header: {e}")))?
        != &csv::StringRecord::from(HEADER.to_vec())
    {
        return Err(invalid("CSV header differs from closed schema"));
    }
    let mut terms = Vec::new();
    for row in reader.deserialize::<CsvTerms>() {
        let r = row.map_err(|e| invalid(format!("CSV row: {e}")))?;
        let announced_on = parse_date(&r.announced_on)?;
        terms.push(ShareExchangeTerms {
            event_id: r.event_id,
            revision: r.revision,
            supersedes_revision: r.supersedes_revision,
            predecessor: r.predecessor,
            successor: r.successor,
            ratio_mantissa: r.ratio_mantissa,
            ratio_scale: r.ratio_scale,
            announced_on,
            visible_from: publication_boundary(announced_on)?,
            conversion_after_close: Some(parse_date(&r.conversion_after_close)?),
            available_from: Some(parse_date(&r.available_from)?),
            source_url: r.source_url,
            source_sha256: r.source_sha256,
            source_pages: r.source_pages,
            rights_from: None,
            ratio_denominator: None,
            availability_is_scheduled: false,
            supporting_source_urls: Vec::new(),
        });
    }
    terms.sort_by(|a, b| (&a.event_id, a.revision).cmp(&(&b.event_id, b.revision)));
    Ok(terms)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CsvEvent {
    event_id: String,
    predecessor: String,
    successor: String,
    ratio_mantissa: u64,
    ratio_scale: u32,
    ratio_denominator: Option<u64>,
    announced_on: String,
    conversion_after_close: String,
    rights_from: String,
    available_from: String,
    availability_announced_on: String,
    availability_is_scheduled: bool,
    source_urls: String,
    availability_source_urls: String,
}

fn valid_url(url: &str) -> bool {
    url.starts_with("https://")
        && url.len() > 8
        && url.len() <= 4096
        && !url.chars().any(char::is_whitespace)
}

fn parse_urls(value: &str) -> Result<Vec<String>, DataError> {
    let urls: Vec<String> =
        serde_json::from_str(value).map_err(|_| invalid("invalid source URLs"))?;
    if urls.is_empty()
        || urls.len() > 16
        || urls.iter().any(|url| !valid_url(url))
        || urls.iter().collect::<BTreeSet<_>>().len() != urls.len()
    {
        return Err(invalid("invalid or duplicate source URLs"));
    }
    Ok(urls)
}

fn parse_events(bytes: &[u8]) -> Result<Vec<ShareExchangeTerms>, DataError> {
    let mut reader = csv::Reader::from_reader(bytes);
    if reader
        .headers()
        .map_err(|e| invalid(format!("CSV header: {e}")))?
        != &csv::StringRecord::from(HEADER_V2.to_vec())
    {
        return Err(invalid("CSV header differs from closed V2 schema"));
    }
    let optional_date = |s: &str| {
        if s.is_empty() {
            Ok(None)
        } else {
            parse_date(s).map(Some)
        }
    };
    let mut terms = Vec::new();
    for row in reader.deserialize::<CsvEvent>() {
        let r = row.map_err(|e| invalid(format!("CSV event: {e}")))?;
        let announced_on = parse_date(&r.announced_on)?;
        let available_from = optional_date(&r.available_from)?;
        let availability_publication = optional_date(&r.availability_announced_on)?;
        let initial_urls = parse_urls(&r.source_urls)?;
        let availability_urls = if r.availability_source_urls.is_empty() {
            Vec::new()
        } else {
            parse_urls(&r.availability_source_urls)?
        };
        if available_from.is_some() != availability_publication.is_some()
            || available_from.is_some() == availability_urls.is_empty()
            || availability_publication.is_some_and(|date| date < announced_on)
            || (r.availability_is_scheduled && available_from.is_none())
        {
            return Err(invalid("availability date/publication/references disagree"));
        }
        let mut initial = ShareExchangeTerms {
            event_id: r.event_id,
            revision: 0,
            supersedes_revision: None,
            predecessor: r.predecessor,
            successor: r.successor,
            ratio_mantissa: r.ratio_mantissa,
            ratio_scale: r.ratio_scale,
            announced_on,
            visible_from: publication_boundary(announced_on)?,
            conversion_after_close: optional_date(&r.conversion_after_close)?,
            available_from: None,
            source_url: initial_urls[0].clone(),
            source_sha256: String::new(),
            source_pages: String::new(),
            rights_from: optional_date(&r.rights_from)?,
            ratio_denominator: r.ratio_denominator,
            availability_is_scheduled: false,
            supporting_source_urls: initial_urls[1..].to_vec(),
        };
        if let Some(publication) = availability_publication {
            let mut complete = initial.clone();
            complete.available_from = available_from;
            complete.availability_is_scheduled = r.availability_is_scheduled;
            for url in availability_urls {
                if url != complete.source_url && !complete.supporting_source_urls.contains(&url) {
                    complete.supporting_source_urls.push(url);
                }
            }
            if publication > announced_on {
                complete.revision = 1;
                complete.supersedes_revision = Some(0);
                complete.announced_on = publication;
                complete.visible_from = publication_boundary(publication)?;
                terms.push(initial);
                initial = complete;
            } else {
                initial = complete;
            }
        }
        terms.push(initial);
    }
    terms.sort_by(|a, b| (&a.event_id, a.revision).cmp(&(&b.event_id, b.revision)));
    validate_terms_version(&terms, &[], true)?;
    Ok(terms)
}

impl AssembledDataEnv {
    /// Read a registered official-reference catalog. Does not enable settlement
    /// in any executor or publish any market-data/warehouse artifact.
    pub fn share_exchange_snapshot(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        allocation_budget_bytes: usize,
    ) -> Result<ShareExchangeSnapshot, DataError> {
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
        let staged = binding.format == FORMAT_V2;
        if (!staged && (binding.format != FORMAT || binding.documents.is_empty()))
            || (staged && !binding.documents.is_empty())
        {
            return Err(invalid("catalog format or document roster mismatch"));
        }
        // Reserve the source roster/owner plus worst-case UTF-8 JSON escaping
        // and CSV decoding before allocating rows; PDFs are read one at a time.
        let metadata = alfars_core::resource::live_bytes(binding)
            .map_err(|_| resource())?
            .checked_mul(8)
            .and_then(|n| n.checked_add(65536))
            .ok_or_else(resource)?;
        let csv_budget = allocation_budget_bytes
            .checked_sub(metadata)
            .ok_or_else(resource)?
            / 16;
        let csv_bytes =
            read_regular_nofollow(Path::new(&binding.root), &binding.relative_path, csv_budget)?;
        let rows = csv_bytes
            .iter()
            .filter(|b| **b == b'\n')
            .count()
            .checked_add(1)
            .ok_or_else(resource)?;
        let retained_bound = csv_bytes
            .len()
            .checked_mul(16)
            .and_then(|n| rows.checked_mul(2048).and_then(|r| n.checked_add(r)))
            .and_then(|n| n.checked_add(metadata))
            .ok_or_else(resource)?;
        let document_budget = allocation_budget_bytes
            .checked_sub(retained_bound)
            .ok_or_else(resource)?;
        let mut documents = Vec::with_capacity(binding.documents.len());
        for document in &binding.documents {
            let bytes = read_regular_nofollow(
                Path::new(&binding.root),
                &document.relative_path,
                document_budget,
            )?;
            if !bytes.starts_with(b"%PDF-")
                || format!("{:x}", Sha256::digest(&bytes)) != document.sha256
            {
                return Err(invalid(
                    "official PDF bytes differ from registered identity",
                ));
            }
            documents.push((document.url.clone(), document.sha256.clone()));
        }
        documents.sort();
        let mut terms = if staged {
            parse_events(&csv_bytes)?
        } else {
            parse_terms(&csv_bytes)?
        };
        validate_terms_version(&terms, &documents, staged)?;
        let used = terms
            .iter()
            .map(|t| (&t.source_url, &t.source_sha256))
            .collect::<BTreeSet<_>>();
        if !staged
            && (used.len() != documents.len()
                || documents.iter().any(|(u, h)| !used.contains(&(u, h))))
        {
            return Err(invalid("unused or missing source document"));
        }
        terms.retain(|t| t.visible_from <= run_cutoff);
        let mut output = ShareExchangeSnapshot {
            schema: if staged { SCHEMA_V2 } else { SCHEMA }.into(),
            catalog: catalog.into(),
            csv_digest: format!("{:x}", Sha256::digest(&csv_bytes)),
            run_cutoff,
            documents,
            terms,
            fingerprint: String::new(),
        };
        output.fingerprint = output.computed_fingerprint()?;
        output.validate_integrity()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assemble, load_config};
    use alfars_core::temporal::ResearchCtx;

    const CATALOG: &str = "cn_public_share_exchange_v1";
    const BUDGET: usize = 2 * 1024 * 1024;

    fn environment() -> AssembledDataEnv {
        assemble(
            &load_config(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("assets/rules/share-exchange/catalog.toml"),
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn visibility(cutoff: Timestamp) -> VisibilityCtx {
        VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(cutoff), 1))
    }

    fn cutoff() -> Timestamp {
        Timestamp::from_civil_utc(2016, 1, 1, 0, 0, 0, 0).unwrap()
    }

    fn snapshot() -> ShareExchangeSnapshot {
        environment()
            .share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
            .unwrap()
    }

    #[test]
    fn share_exchange_source_real_documents() {
        // CR-125 independent reviewer inspected these exact issuer PDFs. These
        // are published terms, not an implementation-generated numeric oracle.
        let source = snapshot();
        assert_eq!(source.terms().len(), 2);
        let hongyuan = source.terms_at("hongyuan-2015", cutoff()).unwrap().unwrap();
        assert_eq!(
            (&*hongyuan.predecessor, &*hongyuan.successor),
            ("000562.SZ", "000166.SZ")
        );
        assert_eq!(
            (hongyuan.ratio_mantissa, hongyuan.ratio_scale),
            (2_049_382_716, 9)
        );
        assert_eq!(
            hongyuan.conversion_after_close,
            Some(Date::from_civil(2015, 1, 23).unwrap())
        );
        assert_eq!(
            hongyuan.available_from,
            Some(Date::from_civil(2015, 1, 26).unwrap())
        );
        assert_eq!(
            hongyuan.source_sha256,
            "a096cf010a5143cf6fac2c8be8b6c6039e95b8af36e347d296e965ce18262ebe"
        );
        let merchants = source
            .terms_at("merchants-a-2015", cutoff())
            .unwrap()
            .unwrap();
        assert_eq!(
            (&*merchants.predecessor, &*merchants.successor),
            ("000024.SZ", "001979.SZ")
        );
        assert_eq!(
            (merchants.ratio_mantissa, merchants.ratio_scale),
            (16_008, 4)
        );
        assert_eq!(
            merchants.conversion_after_close,
            Some(Date::from_civil(2015, 12, 29).unwrap())
        );
        assert_eq!(
            merchants.available_from,
            Some(Date::from_civil(2015, 12, 30).unwrap())
        );
        assert_eq!(
            merchants.source_sha256,
            "2c359aa85013754585aea09bde31b5dc124017ffa082fb6aa4e04bcbfc2118e3"
        );

        // Genuine daily observations independently distinguish conversion from
        // trading. Reading stays inside Data; no price enters the terms owner.
        use super::super::tushare::hive::{partition_file, read_parquet};
        use arrow::array::{Array, Float64Array, StringArray};
        let root = std::env::var_os("ALFARS_TEST_TUSHARE_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".data/tushare"));
        let observation = |day: &str, symbol: &str, field: &str| {
            let batch = read_parquet(&partition_file(
                &root.join("hive"),
                "daily",
                "trade_date",
                day,
            ))
            .unwrap();
            let codes = batch
                .column_by_name("ts_code")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let values = batch
                .column_by_name(field)
                .unwrap()
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            let matches = (0..batch.num_rows())
                .filter(|&r| !codes.is_null(r) && codes.value(r) == symbol)
                .collect::<Vec<_>>();
            assert!(matches.len() <= 1);
            matches.first().map(|&r| {
                assert!(!values.is_null(r));
                values.value(r)
            })
        };
        assert_eq!(observation("20141209", "000562.SZ", "close"), Some(30.5));
        assert_eq!(observation("20150123", "000562.SZ", "close"), None);
        assert_eq!(observation("20150123", "000166.SZ", "close"), None);
        assert_eq!(observation("20150126", "000166.SZ", "close"), Some(19.65));
    }

    #[test]
    fn share_exchange_source_visibility_and_identity() {
        let env = environment();
        let source = snapshot();
        // 00:00 CST Jan 23 is 16:00 UTC Jan 22, not an invented exact
        // announcement timestamp and not 00:00 UTC Jan 23.
        let boundary = Timestamp::from_civil_utc(2015, 1, 22, 16, 0, 0, 0).unwrap();
        let before = Timestamp::from_micros(boundary.micros() - 1);
        assert!(source.terms_at("hongyuan-2015", before).unwrap().is_none());
        assert!(
            source
                .terms_at("hongyuan-2015", boundary)
                .unwrap()
                .is_some()
        );
        assert!(
            source
                .terms_at("merchants-a-2015", boundary)
                .unwrap()
                .is_none()
        );
        assert!(source.terms_at("not-an-event", cutoff()).unwrap().is_none());
        assert!(
            source
                .terms_at(
                    "hongyuan-2015",
                    Timestamp::from_micros(cutoff().micros() + 1)
                )
                .is_err()
        );
        let early = env
            .share_exchange_snapshot(CATALOG, &visibility(before), BUDGET)
            .unwrap();
        assert!(early.terms().is_empty());
        let known = env
            .share_exchange_snapshot(CATALOG, &visibility(boundary), BUDGET)
            .unwrap();
        assert_eq!(known.terms().len(), 1);
        assert_ne!(early.fingerprint(), known.fingerprint());
        assert_eq!(source, snapshot());

        // Invalid revisions are mutations of retained real facts, never new
        // financial evidence. A fabricated correction cannot enter the owner.
        let mut bad = source.clone();
        bad.terms[0].revision = 1;
        assert!(validate_terms(&bad.terms, &bad.documents).is_err());
        let mut duplicate = source.terms().to_vec();
        duplicate.insert(1, duplicate[0].clone());
        assert!(validate_terms(&duplicate, &source.documents).is_err());
        duplicate[1].revision = 1;
        duplicate[1].supersedes_revision = Some(0);
        assert!(validate_terms(&duplicate, &source.documents).is_err()); // Same-time revision.
        let mut bad = source.clone();
        bad.terms[0].ratio_mantissa = 0;
        assert!(bad.validate_integrity().is_err());
        let mut bad = source.clone();
        bad.terms[0].successor = "200024.SZ".into();
        assert!(bad.validate_integrity().is_err()); // B-share substitution.
        let mut bad = source.clone();
        bad.terms[0].available_from = Some(Date::from_civil(2015, 1, 22).unwrap());
        assert!(bad.validate_integrity().is_err());
        bad.terms[0].available_from = bad.terms[0].conversion_after_close;
        assert!(validate_terms(&bad.terms, &bad.documents).is_err());
    }

    #[test]
    fn share_exchange_source_reopen_and_reject() {
        let source = snapshot();
        let encoded = serde_json::to_vec(&source).unwrap();
        let reopened: ShareExchangeSnapshot = serde_json::from_slice(&encoded).unwrap();
        reopened.validate_integrity().unwrap();
        assert_eq!(reopened, source);
        assert!(
            serde_json::from_slice::<ShareExchangeSnapshot>(&encoded[..encoded.len() - 1]).is_err()
        );
        let mut changed = reopened.clone();
        changed.terms[0].ratio_mantissa += 1;
        assert!(changed.validate_integrity().is_err());
        let mut changed = reopened.clone();
        changed.schema = "share-exchange-snapshot.v2".into();
        assert!(changed.validate_integrity().is_err());

        let mut env = environment();
        assert!(matches!(
            env.share_exchange_snapshot(CATALOG, &visibility(cutoff()), 1),
            Err(DataError::ResourceLimit { .. })
        ));
        assert!(
            env.share_exchange_snapshot("missing", &visibility(cutoff()), BUDGET)
                .is_err()
        );
        let error = env
            .account_rule_snapshot(CATALOG, &visibility(cutoff()), &[], &[], "unused", BUDGET)
            .unwrap_err();
        assert!(format!("{error}").contains("format mismatch"));

        let temp = tempfile::tempdir().unwrap();
        let binding = env.rule_catalogs.get_mut(CATALOG).unwrap();
        std::fs::copy(
            Path::new(&binding.root).join(&binding.relative_path),
            temp.path().join("terms.csv"),
        )
        .unwrap();
        std::fs::create_dir(temp.path().join("documents")).unwrap();
        for doc in &binding.documents {
            std::fs::copy(
                Path::new(&binding.root).join(&doc.relative_path),
                temp.path().join(&doc.relative_path),
            )
            .unwrap();
        }
        binding.root = temp.path().to_str().unwrap().into();
        assert_eq!(
            source,
            env.share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
                .unwrap()
        );

        // Reordering authentic source rows retains exact facts; the changed
        // source bytes still produce a different frozen source identity.
        let path = temp.path().join("terms.csv");
        let csv = std::fs::read_to_string(&path).unwrap();
        let rows = csv.lines().collect::<Vec<_>>();
        std::fs::write(&path, format!("{}\n{}\n{}\n", rows[0], rows[2], rows[1])).unwrap();
        let reordered = env
            .share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
            .unwrap();
        assert_eq!(source.terms(), reordered.terms());
        assert_ne!(source.fingerprint(), reordered.fingerprint());
        std::fs::write(&path, &csv).unwrap();
        let pdf = temp
            .path()
            .join(&env.rule_catalogs[CATALOG].documents[0].relative_path);
        let mut bytes = std::fs::read(&pdf).unwrap();
        bytes[0] ^= 1;
        std::fs::write(&pdf, bytes).unwrap();
        assert!(
            env.share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
                .is_err()
        );
        // A previously issued owner reopens without substituting corrupted
        // current files; rebuilding from those files remains forbidden.
        reopened.validate_integrity().unwrap();
        std::fs::remove_file(&pdf).unwrap();
        assert!(
            env.share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
                .is_err()
        );
        env.rule_catalogs.get_mut(CATALOG).unwrap().format =
            "alfars-cn-cash-equity-rules-v1".into();
        assert!(
            env.share_exchange_snapshot(CATALOG, &visibility(cutoff()), BUDGET)
                .is_err()
        );
    }

    fn staged_source() -> ShareExchangeSnapshot {
        assemble(
            &load_config(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("assets/rules/share-exchange/catalog-v2.toml"),
            )
            .unwrap(),
        )
        .unwrap()
        .share_exchange_snapshot(
            "cn_public_share_exchange_v2",
            &visibility(Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap()),
            BUDGET,
        )
        .unwrap()
    }

    #[test]
    fn share_exchange_staged_source_real() {
        let s = staged_source();
        assert_eq!(s.schema_version(), 2);
        assert!(s.documents.is_empty());
        // Exact financial facts from the nine cited issuer events, not prices
        // inferred from the implementation or hypothetical market observations.
        let expected = [
            (
                "bailian-2011",
                "600631.SH",
                "600827.SH",
                861,
                3,
                None,
                "20110819",
                "20110823",
                "20110829",
                "20110831",
                true,
                false,
            ),
            (
                "cnr-2015",
                "601299.SH",
                "601766.SH",
                110,
                2,
                None,
                "20150518",
                "20150520",
                "20150601",
                "20150604",
                true,
                false,
            ),
            (
                "haitong-2025",
                "600837.SH",
                "601211.SH",
                62,
                2,
                None,
                "20250226",
                "20250304",
                "20250314",
                "20250317",
                true,
                false,
            ),
            (
                "heavy-2025",
                "601989.SH",
                "600150.SH",
                1339,
                4,
                None,
                "20250830",
                "20250905",
                "20250912",
                "20250916",
                true,
                false,
            ),
            (
                "hongyuan-2015",
                "000562.SZ",
                "000166.SZ",
                2049382716,
                9,
                None,
                "20150122",
                "20150123",
                "20150122",
                "20150126",
                false,
                false,
            ),
            (
                "merchants-a-2015",
                "000024.SZ",
                "001979.SZ",
                16008,
                4,
                None,
                "20151228",
                "20151229",
                "20151228",
                "20151230",
                false,
                false,
            ),
            (
                "midea-2013",
                "000527.SZ",
                "000333.SZ",
                3447,
                4,
                None,
                "20130912",
                "20130917",
                "20130912",
                "20130918",
                false,
                false,
            ),
            (
                "oriental-2015",
                "600832.SH",
                "600637.SH",
                20,
                0,
                Some(61),
                "20150518",
                "20150520",
                "20150529",
                "20150603",
                true,
                true,
            ),
            (
                "wugang-2017",
                "600005.SH",
                "600019.SH",
                56,
                2,
                None,
                "20170208",
                "20170214",
                "20170222",
                "20170227",
                true,
                false,
            ),
        ];
        assert_eq!(s.terms.len(), 15);
        for (
            id,
            old,
            new,
            mantissa,
            scale,
            denominator,
            announced,
            recognized,
            availability_publication,
            available,
            rights,
            scheduled,
        ) in expected
        {
            let initial_cutoff = publication_boundary(parse_date(announced).unwrap()).unwrap();
            let initial = s.terms_at(id, initial_cutoff).unwrap().unwrap();
            assert_eq!((&*initial.predecessor, &*initial.successor), (old, new));
            assert_eq!(
                (
                    initial.ratio_mantissa,
                    initial.ratio_scale,
                    initial.ratio_denominator
                ),
                (mantissa, scale, denominator)
            );
            assert_eq!(initial.recognition_date(), parse_date(recognized).unwrap());
            assert_eq!(initial.rights_from.is_some(), rights);
            assert_eq!(initial.announced_on, parse_date(announced).unwrap());
            assert!(initial.source_sha256.is_empty() && initial.source_pages.is_empty());
            let published =
                publication_boundary(parse_date(availability_publication).unwrap()).unwrap();
            let complete = s.terms_at(id, published).unwrap().unwrap();
            assert_eq!(
                complete.available_from,
                Some(parse_date(available).unwrap())
            );
            assert_eq!(complete.availability_is_scheduled, scheduled);
            if published > initial_cutoff {
                assert!(initial.available_from.is_none());
                assert!(
                    s.terms_at(id, Timestamp::from_micros(published.micros() - 1))
                        .unwrap()
                        .unwrap()
                        .available_from
                        .is_none()
                );
                assert_eq!(complete.revision, 1);
            }
        }
        let bytes = serde_json::to_vec(&s).unwrap();
        let reopened: ShareExchangeSnapshot = serde_json::from_slice(&bytes).unwrap();
        reopened.validate_integrity().unwrap();
        assert_eq!(s, reopened);
        let old = snapshot();
        assert_eq!(old.schema_version(), 1);
        for term in old.terms() {
            let value = serde_json::to_value(term).unwrap();
            assert_eq!(value.as_object().unwrap().len(), 14);
            assert!(value["conversion_after_close"].is_number());
            assert!(value["available_from"].is_number());
        }
    }

    #[test]
    fn share_exchange_staged_source_reject() {
        let source = staged_source();
        for mutation in 0..7 {
            let mut bad = source.clone();
            match mutation {
                0 => bad.terms[1].ratio_mantissa += 1,
                1 => bad.terms[0].conversion_after_close = bad.terms[0].rights_from,
                2 => bad.terms[1].announced_on = bad.terms[0].announced_on,
                3 => bad.terms[0].ratio_denominator = Some(0),
                4 => bad.terms[0].availability_is_scheduled = true,
                5 => bad.terms[0].source_sha256 = "unavailable".into(),
                _ => {
                    let url = bad.terms[0].source_url.clone();
                    bad.terms[0].supporting_source_urls.push(url);
                }
            }
            bad.fingerprint = bad.computed_fingerprint().unwrap();
            assert!(bad.validate_integrity().is_err(), "mutation {mutation}");
        }
        let csv = include_bytes!("../../assets/rules/share-exchange/events-v2.csv");
        let mut duplicate = csv.to_vec();
        let row = csv.split(|c| *c == b'\n').nth(1).unwrap();
        duplicate.extend_from_slice(row);
        duplicate.push(b'\n');
        assert!(parse_events(&duplicate).is_err());
        assert!(parse_terms(csv).is_err());
        assert!(
            parse_events(include_bytes!(
                "../../assets/rules/share-exchange/terms.csv"
            ))
            .is_err()
        );
    }
}
