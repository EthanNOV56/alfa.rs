//! Shared L0 corporate-action contracts (`ShareExchangeTerms`, `CorporateActionKind`,
//! `CorporateActionEvent`) so `alfars-data`, `alfars-executor`, and higher crates share
//! one canonical PIT-safe corporate-action representation without upward dependencies.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::temporal::{Date, Timestamp};

/// Validation or conversion error on L0 corporate-action contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorporateActionError {
    InvalidEventId {
        detail: String,
    },
    InvalidRevision {
        revision: u32,
        supersedes_revision: Option<u32>,
        detail: String,
    },
    InvalidSymbol {
        detail: String,
    },
    InvalidRatio {
        detail: String,
    },
    InvalidDateOrder {
        detail: String,
    },
    InvalidTerms {
        detail: String,
    },
    KindMismatch {
        expected: &'static str,
        found: &'static str,
    },
}

impl fmt::Display for CorporateActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEventId { detail } => {
                write!(f, "invalid corporate action event_id: {detail}")
            }
            Self::InvalidRevision {
                revision,
                supersedes_revision,
                detail,
            } => write!(
                f,
                "invalid corporate action revision (revision={revision}, supersedes={supersedes_revision:?}): {detail}"
            ),
            Self::InvalidSymbol { detail } => {
                write!(f, "invalid corporate action symbol: {detail}")
            }
            Self::InvalidRatio { detail } => write!(f, "invalid corporate action ratio: {detail}"),
            Self::InvalidDateOrder { detail } => {
                write!(f, "invalid corporate action date ordering: {detail}")
            }
            Self::InvalidTerms { detail } => write!(f, "invalid corporate action terms: {detail}"),
            Self::KindMismatch { expected, found } => write!(
                f,
                "corporate action kind mismatch: expected {expected}, found {found}"
            ),
        }
    }
}

impl std::error::Error for CorporateActionError {}

fn validate_event_id(event_id: &str) -> Result<(), CorporateActionError> {
    if event_id.is_empty() || event_id.len() > 128 {
        return Err(CorporateActionError::InvalidEventId {
            detail: "event_id must be 1..=128 bytes".into(),
        });
    }
    if !event_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(CorporateActionError::InvalidEventId {
            detail: "event_id must contain only ASCII alphanumeric, '-', or '_' characters".into(),
        });
    }
    Ok(())
}

fn validate_revision(
    revision: u32,
    supersedes_revision: Option<u32>,
) -> Result<(), CorporateActionError> {
    if revision == 0 {
        if supersedes_revision.is_some() {
            return Err(CorporateActionError::InvalidRevision {
                revision,
                supersedes_revision,
                detail: "revision 0 must not supersede a prior revision".into(),
            });
        }
    } else if supersedes_revision != Some(revision - 1) {
        return Err(CorporateActionError::InvalidRevision {
            revision,
            supersedes_revision,
            detail: format!(
                "revision {revision} must supersede revision {}",
                revision - 1
            ),
        });
    }
    Ok(())
}

/// Exact official terms for ordinary public A-share holders. Account-level
/// fractional allocation, encumbrances, B shares and cash elections are excluded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareExchangeTerms {
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub event_id: String,
    pub revision: u32,
    pub supersedes_revision: Option<u32>,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub predecessor: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub successor: String,
    pub ratio_mantissa: u64,
    pub ratio_scale: u32,
    pub announced_on: Date,
    pub visible_from: Timestamp,
    pub conversion_after_close: Option<Date>,
    pub available_from: Option<Date>,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub source_url: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub source_sha256: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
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
        deserialize_with = "crate::resource::deserialize_vec_string"
    )]
    pub supporting_source_urls: Vec<String>,
}

impl ShareExchangeTerms {
    pub fn recognition_date(&self) -> Date {
        self.conversion_after_close
            .or(self.rights_from)
            .expect("validated recognition date") // policy: allow-expect
    }

    pub fn try_recognition_date(&self) -> Option<Date> {
        match (self.conversion_after_close, self.rights_from) {
            (Some(date), None) | (None, Some(date)) => Some(date),
            _ => None,
        }
    }

    pub fn ratio(&self) -> f64 {
        self.ratio_mantissa as f64
            / 10f64.powi(self.ratio_scale as i32)
            / self.ratio_denominator.unwrap_or(1) as f64
    }

    /// Validate structural, ratio, revision, and date-order invariants of share-exchange terms.
    pub fn validate(&self) -> Result<(), CorporateActionError> {
        validate_event_id(&self.event_id)?;
        validate_revision(self.revision, self.supersedes_revision)?;
        if self.predecessor.trim().is_empty() || self.successor.trim().is_empty() {
            return Err(CorporateActionError::InvalidSymbol {
                detail: "predecessor and successor symbols must be non-empty".into(),
            });
        }
        if self.predecessor == self.successor {
            return Err(CorporateActionError::InvalidSymbol {
                detail: "predecessor and successor symbols must differ".into(),
            });
        }
        if self.ratio_mantissa == 0 {
            return Err(CorporateActionError::InvalidRatio {
                detail: "ratio_mantissa must be > 0".into(),
            });
        }
        if self.ratio_scale > 9 {
            return Err(CorporateActionError::InvalidRatio {
                detail: format!("ratio_scale {} exceeds maximum 9", self.ratio_scale),
            });
        }
        if self.ratio_denominator == Some(0) {
            return Err(CorporateActionError::InvalidRatio {
                detail: "ratio_denominator must be > 0 when present".into(),
            });
        }
        let ratio = self.ratio();
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(CorporateActionError::InvalidRatio {
                detail: format!("computed share-exchange ratio is invalid: {ratio}"),
            });
        }
        let recognition =
            self.try_recognition_date()
                .ok_or_else(|| CorporateActionError::InvalidDateOrder {
                    detail: "exactly one of conversion_after_close or rights_from is required"
                        .into(),
                })?;
        if self.revision == 0 && self.announced_on >= recognition {
            return Err(CorporateActionError::InvalidDateOrder {
                detail: "initial revision announced_on must precede recognition date".into(),
            });
        }
        if let Some(avail) = self.available_from
            && avail <= recognition
        {
            return Err(CorporateActionError::InvalidDateOrder {
                detail: "available_from must be strictly after recognition date".into(),
            });
        }
        if self.availability_is_scheduled && self.available_from.is_none() {
            return Err(CorporateActionError::InvalidTerms {
                detail: "availability_is_scheduled requires available_from".into(),
            });
        }
        Ok(())
    }
}

/// Discriminated corporate-action payload shared across data, portfolio, and execution layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)] // Cold corporate-action metadata DTO (low-frequency events); keeps flat `CorporateActionKind::ShareExchange(ShareExchangeTerms)` ergonomics
pub enum CorporateActionKind {
    ShareExchange(ShareExchangeTerms),
    CashDividend {
        cash_per_share: f64,
        #[serde(deserialize_with = "crate::resource::deserialize_string")]
        currency: String,
    },
    StockSplit {
        ratio_numerator: u64,
        ratio_denominator: u64,
    },
    RightsIssue {
        ratio: f64,
        subscription_price: f64,
    },
    Delisting,
}

impl CorporateActionKind {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::ShareExchange(_) => "share_exchange",
            Self::CashDividend { .. } => "cash_dividend",
            Self::StockSplit { .. } => "stock_split",
            Self::RightsIssue { .. } => "rights_issue",
            Self::Delisting => "delisting",
        }
    }
}

/// Point-in-time corporate action event envelope carrying revision lineage,
/// publication visibility (`visible_from`), effective date, and typed payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorporateActionEvent {
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub event_id: String,
    pub revision: u32,
    pub supersedes_revision: Option<u32>,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub subject_symbol: String,
    pub announced_on: Date,
    pub visible_from: Timestamp,
    pub effective_on: Date,
    pub available_from: Option<Date>,
    pub kind: CorporateActionKind,
}

impl CorporateActionEvent {
    /// Validate envelope invariants and kind-specific payload invariants.
    pub fn validate(&self) -> Result<(), CorporateActionError> {
        validate_event_id(&self.event_id)?;
        validate_revision(self.revision, self.supersedes_revision)?;
        if self.subject_symbol.trim().is_empty() {
            return Err(CorporateActionError::InvalidSymbol {
                detail: "subject_symbol must be non-empty".into(),
            });
        }
        if let Some(avail) = self.available_from
            && avail < self.effective_on
        {
            return Err(CorporateActionError::InvalidDateOrder {
                detail: "available_from must not precede effective_on".into(),
            });
        }
        match &self.kind {
            CorporateActionKind::ShareExchange(terms) => {
                terms.validate()?;
                let recognition = terms.try_recognition_date();
                if terms.event_id != self.event_id
                    || terms.revision != self.revision
                    || terms.supersedes_revision != self.supersedes_revision
                    || terms.predecessor != self.subject_symbol
                    || terms.announced_on != self.announced_on
                    || terms.visible_from != self.visible_from
                    || recognition != Some(self.effective_on)
                    || terms.available_from != self.available_from
                {
                    return Err(CorporateActionError::InvalidTerms {
                        detail: "ShareExchange payload fields disagree with CorporateActionEvent envelope".into(),
                    });
                }
            }
            CorporateActionKind::CashDividend {
                cash_per_share,
                currency,
            } => {
                if !cash_per_share.is_finite() || *cash_per_share <= 0.0 {
                    return Err(CorporateActionError::InvalidTerms {
                        detail: "cash_per_share must be finite and > 0".into(),
                    });
                }
                if currency.trim().is_empty() {
                    return Err(CorporateActionError::InvalidTerms {
                        detail: "currency must be non-empty".into(),
                    });
                }
            }
            CorporateActionKind::StockSplit {
                ratio_numerator,
                ratio_denominator,
            } => {
                if *ratio_numerator == 0 || *ratio_denominator == 0 {
                    return Err(CorporateActionError::InvalidRatio {
                        detail:
                            "stock split ratio_numerator and ratio_denominator must both be > 0"
                                .into(),
                    });
                }
            }
            CorporateActionKind::RightsIssue {
                ratio,
                subscription_price,
            } => {
                if !ratio.is_finite() || *ratio <= 0.0 {
                    return Err(CorporateActionError::InvalidRatio {
                        detail: "rights issue ratio must be finite and > 0".into(),
                    });
                }
                if !subscription_price.is_finite() || *subscription_price < 0.0 {
                    return Err(CorporateActionError::InvalidTerms {
                        detail: "rights issue subscription_price must be finite and >= 0".into(),
                    });
                }
            }
            CorporateActionKind::Delisting => {}
        }
        Ok(())
    }

    /// Returns `true` iff this corporate-action revision is point-in-time visible at `cutoff`.
    pub fn is_visible_at(&self, cutoff: Timestamp) -> bool {
        self.visible_from <= cutoff
    }

    /// Borrow inner `ShareExchangeTerms` if this event is a `ShareExchange`.
    pub fn as_share_exchange(&self) -> Option<&ShareExchangeTerms> {
        match &self.kind {
            CorporateActionKind::ShareExchange(terms) => Some(terms),
            _ => None,
        }
    }
}

impl From<ShareExchangeTerms> for CorporateActionEvent {
    fn from(terms: ShareExchangeTerms) -> Self {
        let effective_on = terms
            .conversion_after_close
            .or(terms.rights_from)
            .unwrap_or(terms.announced_on);
        Self {
            event_id: terms.event_id.clone(),
            revision: terms.revision,
            supersedes_revision: terms.supersedes_revision,
            subject_symbol: terms.predecessor.clone(),
            announced_on: terms.announced_on,
            visible_from: terms.visible_from,
            effective_on,
            available_from: terms.available_from,
            kind: CorporateActionKind::ShareExchange(terms),
        }
    }
}

impl TryFrom<&CorporateActionEvent> for ShareExchangeTerms {
    type Error = CorporateActionError;

    fn try_from(event: &CorporateActionEvent) -> Result<Self, Self::Error> {
        match &event.kind {
            CorporateActionKind::ShareExchange(terms) => Ok(terms.clone()),
            other => Err(CorporateActionError::KindMismatch {
                expected: "share_exchange",
                found: other.kind_name(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_terms() -> ShareExchangeTerms {
        ShareExchangeTerms {
            event_id: "hongyuan-2015".into(),
            revision: 0,
            supersedes_revision: None,
            predecessor: "000562.SZ".into(),
            successor: "000166.SZ".into(),
            ratio_mantissa: 2_049_382_716,
            ratio_scale: 9,
            announced_on: Date::from_civil(2015, 1, 22).unwrap(),
            visible_from: Timestamp::from_civil_utc(2015, 1, 22, 16, 0, 0, 0).unwrap(),
            conversion_after_close: Some(Date::from_civil(2015, 1, 23).unwrap()),
            available_from: Some(Date::from_civil(2015, 1, 26).unwrap()),
            source_url: "https://example.org/hongyuan.pdf".into(),
            source_sha256: "a".repeat(64),
            source_pages: "1;2".into(),
            rights_from: None,
            ratio_denominator: None,
            availability_is_scheduled: false,
            supporting_source_urls: Vec::new(),
        }
    }

    #[test]
    fn share_exchange_terms_wire_format_and_roundtrip_preserved() {
        let terms = sample_terms();
        terms.validate().unwrap();
        assert_eq!(
            terms.recognition_date(),
            Date::from_civil(2015, 1, 23).unwrap()
        );
        assert!((terms.ratio() - 2.049_382_716).abs() < 1e-12);

        let json = serde_json::to_string(&terms).unwrap();
        // Default optional fields must remain omitted to preserve exact SHA-256 snapshot fingerprints.
        assert!(!json.contains("rights_from"));
        assert!(!json.contains("ratio_denominator"));
        assert!(!json.contains("availability_is_scheduled"));
        assert!(!json.contains("supporting_source_urls"));

        let decoded: ShareExchangeTerms = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, terms);

        // Unknown field must still be rejected by #[serde(deny_unknown_fields)].
        let mut obj: serde_json::Value = serde_json::from_str(&json).unwrap();
        obj.as_object_mut()
            .unwrap()
            .insert("unexpected".into(), serde_json::json!(1));
        assert!(serde_json::from_value::<ShareExchangeTerms>(obj).is_err());
    }

    #[test]
    fn corporate_action_event_share_exchange_conversion_and_serde_roundtrip() {
        let terms = sample_terms();
        let event = CorporateActionEvent::from(terms.clone());
        event.validate().unwrap();
        assert_eq!(event.event_id, "hongyuan-2015");
        assert_eq!(event.subject_symbol, "000562.SZ");
        assert_eq!(event.effective_on, Date::from_civil(2015, 1, 23).unwrap());
        assert_eq!(event.as_share_exchange(), Some(&terms));

        let recovered = ShareExchangeTerms::try_from(&event).unwrap();
        assert_eq!(recovered, terms);

        let json = serde_json::to_string(&event).unwrap();
        assert!(json.contains("\"kind\":\"share_exchange\""));
        let decoded: CorporateActionEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, event);
        decoded.validate().unwrap();
    }

    #[test]
    fn corporate_action_event_pit_visibility_boundary() {
        let event = CorporateActionEvent::from(sample_terms());
        let boundary = event.visible_from;
        let just_before = Timestamp::from_micros(boundary.micros() - 1);
        let just_after = Timestamp::from_micros(boundary.micros() + 1);
        assert!(!event.is_visible_at(just_before));
        assert!(event.is_visible_at(boundary));
        assert!(event.is_visible_at(just_after));
    }

    #[test]
    fn corporate_action_event_rejects_invalid_ratio_and_revision() {
        let mut bad_ratio = sample_terms();
        bad_ratio.ratio_mantissa = 0;
        assert!(matches!(
            bad_ratio.validate(),
            Err(CorporateActionError::InvalidRatio { .. })
        ));

        let mut bad_denom = sample_terms();
        bad_denom.ratio_denominator = Some(0);
        assert!(matches!(
            bad_denom.validate(),
            Err(CorporateActionError::InvalidRatio { .. })
        ));

        let mut bad_rev = sample_terms();
        bad_rev.revision = 2;
        bad_rev.supersedes_revision = Some(0);
        assert!(matches!(
            bad_rev.validate(),
            Err(CorporateActionError::InvalidRevision { .. })
        ));

        let split_bad = CorporateActionEvent {
            event_id: "split-2024".into(),
            revision: 0,
            supersedes_revision: None,
            subject_symbol: "000001.SZ".into(),
            announced_on: Date::from_civil(2024, 5, 1).unwrap(),
            visible_from: Timestamp::from_civil_utc(2024, 5, 1, 16, 0, 0, 0).unwrap(),
            effective_on: Date::from_civil(2024, 5, 10).unwrap(),
            available_from: None,
            kind: CorporateActionKind::StockSplit {
                ratio_numerator: 2,
                ratio_denominator: 0,
            },
        };
        assert!(matches!(
            split_bad.validate(),
            Err(CorporateActionError::InvalidRatio { .. })
        ));

        // Non-ShareExchange TryFrom must return KindMismatch.
        assert!(matches!(
            ShareExchangeTerms::try_from(&split_bad),
            Err(CorporateActionError::KindMismatch {
                expected: "share_exchange",
                found: "stock_split",
            })
        ));
    }
}
