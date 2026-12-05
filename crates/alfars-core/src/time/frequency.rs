//! Frequency taxonomy and directional resampling guardrails.

use super::error::TemporalError;

/// Canonical bar/panel frequency taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Frequency {
    M1,
    M5,
    M15,
    M30,
    H1,
    H8,
    D1,
    W1,
    MN1,
    /// Calendar-quarter frequency (variable length; excluded from fixed-period ratios).
    Q1,
}

impl Frequency {
    pub(crate) const fn period_micros(self) -> Option<u64> {
        match self {
            Self::M1 => Some(60_000_000),
            Self::M5 => Some(300_000_000),
            Self::M15 => Some(900_000_000),
            Self::M30 => Some(1_800_000_000),
            Self::H1 => Some(3_600_000_000),
            Self::H8 => Some(28_800_000_000),
            Self::D1 => Some(86_400_000_000),
            Self::W1 => Some(604_800_000_000),
            Self::MN1 => Some(2_592_000_000_000),
            Self::Q1 => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::M1 => "M1",
            Self::M5 => "M5",
            Self::M15 => "M15",
            Self::M30 => "M30",
            Self::H1 => "H1",
            Self::H8 => "H8",
            Self::D1 => "D1",
            Self::W1 => "W1",
            Self::MN1 => "MN1",
            Self::Q1 => "Q1",
        }
    }
}

/// Declared resampling rule validated by `check_frequency`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResampleRule {
    DownFirst,
    DownLast,
    DownMean,
    DownSum,
    UpForwardFill,
    UpForbidden,
    /// Dedicated causal `Q1 -> D1` alignment rule.
    AsofPrevQuarterV1,
}

/// Validate a `(from, to, rule)` resampling transition against the frequency guardrail.
pub const fn check_frequency(
    from: Frequency,
    to: Frequency,
    rule: ResampleRule,
) -> Result<(), TemporalError> {
    if matches!(rule, ResampleRule::AsofPrevQuarterV1) {
        return if matches!((from, to), (Frequency::Q1, Frequency::D1)) {
            Ok(())
        } else {
            Err(TemporalError::FrequencyGuardrail { from, to })
        };
    }

    if matches!(
        (from, to),
        (Frequency::M1, Frequency::M1)
            | (Frequency::M5, Frequency::M5)
            | (Frequency::M15, Frequency::M15)
            | (Frequency::M30, Frequency::M30)
            | (Frequency::H1, Frequency::H1)
            | (Frequency::H8, Frequency::H8)
            | (Frequency::D1, Frequency::D1)
            | (Frequency::W1, Frequency::W1)
            | (Frequency::MN1, Frequency::MN1)
            | (Frequency::Q1, Frequency::Q1)
    ) {
        return Ok(());
    }

    let (Some(from_period), Some(to_period)) = (from.period_micros(), to.period_micros()) else {
        return Err(TemporalError::FrequencyGuardrail { from, to });
    };

    if from_period < to_period {
        match rule {
            ResampleRule::DownFirst
            | ResampleRule::DownLast
            | ResampleRule::DownMean
            | ResampleRule::DownSum => Ok(()),
            ResampleRule::UpForwardFill
            | ResampleRule::UpForbidden
            | ResampleRule::AsofPrevQuarterV1 => {
                Err(TemporalError::FrequencyGuardrail { from, to })
            }
        }
    } else if from_period > to_period {
        match rule {
            ResampleRule::UpForwardFill => Ok(()),
            ResampleRule::DownFirst
            | ResampleRule::DownLast
            | ResampleRule::DownMean
            | ResampleRule::DownSum
            | ResampleRule::UpForbidden
            | ResampleRule::AsofPrevQuarterV1 => {
                Err(TemporalError::FrequencyGuardrail { from, to })
            }
        }
    } else {
        Ok(())
    }
}
