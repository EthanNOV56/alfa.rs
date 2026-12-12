use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use chrono::NaiveDate;

use super::*;

fn t(s: &str) -> Timestamp {
    let (date, time) = s.split_once('T').expect("timestamp literal");
    let mut dp = date.split('-');
    let y: i32 = dp.next().unwrap().parse().unwrap();
    let mo: u8 = dp.next().unwrap().parse().unwrap();
    let d: u8 = dp.next().unwrap().parse().unwrap();
    let mut tp = time.split(':');
    let h: u8 = tp.next().unwrap().parse().unwrap();
    let mi: u8 = tp.next().unwrap().parse().unwrap();
    let sec: u8 = tp.next().unwrap().parse().unwrap();
    Timestamp::from_civil_utc(y, mo, d, h, mi, sec, 0).unwrap()
}

fn date(s: &str) -> Date {
    let mut it = s.split('-');
    Date::from_civil(
        it.next().unwrap().parse().unwrap(),
        it.next().unwrap().parse().unwrap(),
        it.next().unwrap().parse().unwrap(),
    )
    .unwrap()
}

fn td(s: &str) -> TradingDate {
    TradingDate::from(date(s))
}

fn trading_day(s: &str, windows: &[(&str, &str)]) -> CalendarDay {
    CalendarDay {
        date: date(s),
        sessions: windows.iter().map(|(o, c)| (t(o), t(c))).collect(),
        tags: vec![],
    }
}

fn facts(
    kind: CalendarKind,
    market: &str,
    version: CalendarVersion,
    days: Vec<CalendarDay>,
) -> Arc<CalendarFacts> {
    Arc::new(CalendarFacts {
        kind,
        version,
        market: market.to_string(),
        days,
        published_at: t("2024-01-01T00:00:00"),
    })
}

fn set_from(items: Vec<Arc<CalendarFacts>>) -> CalendarSet {
    let mut set = CalendarSet::new();
    for item in items {
        set.insert(item).unwrap();
    }
    set
}

fn trading_calendar(days: Vec<CalendarDay>) -> CalendarSemantics {
    let set = set_from(vec![facts(
        CalendarKind::Trading,
        "CN",
        CalendarVersion::Official,
        days,
    )]);
    CalendarSemantics::new(&set).unwrap()
}

#[test]
fn lane1_session_attribution_unique() {
    let cal = trading_calendar(vec![
        trading_day(
            "2024-01-02",
            &[
                ("2024-01-02T09:30:00", "2024-01-02T11:30:00"),
                ("2024-01-02T13:00:00", "2024-01-02T15:00:00"),
            ],
        ),
        trading_day(
            "2024-01-03",
            &[("2024-01-03T09:30:00", "2024-01-03T11:30:00")],
        ),
        trading_day(
            "2024-01-05",
            &[("2024-01-05T09:30:00", "2024-01-05T11:30:00")],
        ),
    ]);
    let d2 = td("2024-01-02");
    let d3 = td("2024-01-03");
    let d5 = td("2024-01-05");
    assert_eq!(cal.trading_date_of(t("2024-01-02T10:00:00")), Ok(d2));
    assert_eq!(cal.trading_date_of(t("2024-01-03T14:00:00")), Ok(d3));
    assert_eq!(cal.trading_date_of(t("2024-01-02T23:00:00")), Ok(d2));
    // Saturday 2024-01-06 maps to the previous trading day 2024-01-05.
    assert_eq!(cal.trading_date_of(t("2024-01-06T10:00:00")), Ok(d5));
}

#[test]
fn lane1_trading_date_attribution_fails_closed_before_first_day() {
    let cal = trading_calendar(vec![
        trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        ),
        trading_day(
            "2024-01-03",
            &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
        ),
        trading_day(
            "2024-01-04",
            &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
        ),
        trading_day(
            "2024-01-05",
            &[("2024-01-05T09:30:00", "2024-01-05T15:00:00")],
        ),
    ]);
    // DEBT-065 fix: timestamps strictly preceding the first trading day fail closed.
    let before = t("2024-01-01T18:00:00");
    assert_eq!(
        cal.trading_date_of(before),
        Err(TemporalError::TimestampBeforeCalendar {
            at: before,
            first_day: td("2024-01-02"),
        })
    );
    // All timestamps on or after 2024-01-02 resolve cleanly without panicking.
    for day in 2..=8 {
        for hour in [0, 6, 12, 18] {
            let at = Timestamp::from_civil_utc(2024, 1, day, hour, 0, 0, 0).unwrap();
            assert!(cal.trading_date_of(at).is_ok());
        }
    }
}

#[test]
fn lane1_official_supersedes_forecast_and_stale_rejected() {
    let mut set = CalendarSet::new();
    set.insert(facts(
        CalendarKind::Trading,
        "CN",
        CalendarVersion::Forecast,
        vec![trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        )],
    ))
    .unwrap();
    let old = CalendarSemantics::new(&set).unwrap();
    assert_eq!(old.version(), CalendarVersion::Forecast);
    assert!(old.check_fresh().is_ok());

    set.insert(facts(
        CalendarKind::Trading,
        "CN",
        CalendarVersion::Official,
        vec![trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        )],
    ))
    .unwrap();
    let fresh = CalendarSemantics::new(&set).unwrap();
    assert_eq!(fresh.version(), CalendarVersion::Official);
    assert!(fresh.check_fresh().is_ok());

    let expected_stale = TemporalError::StaleCalendar {
        have: CalendarVersion::Forecast,
        current: CalendarVersion::Official,
    };
    assert_eq!(old.check_fresh(), Err(expected_stale.clone()));
    assert_eq!(
        old.trading_date_of(t("2024-01-02T10:00:00")),
        Err(expected_stale)
    );

    // Infallible accessors fail fast on a stale handle.
    assert!(catch_unwind(AssertUnwindSafe(|| old.version())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| old.market())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| old.day_kind(td("2024-01-02")))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| old.sessions_of(td("2024-01-02")))).is_err());
}

#[test]
fn cloned_calendar_set_has_isolated_staleness_generation() {
    let mut set_a = CalendarSet::new();
    set_a
        .insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ))
        .unwrap();

    let set_b = set_a.clone();
    let sem_a = CalendarSemantics::new(&set_a).unwrap();
    let sem_b = CalendarSemantics::new(&set_b).unwrap();

    set_a
        .insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Official,
            vec![trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            )],
        ))
        .unwrap();

    // Mutating clone A invalidates semantics derived from A...
    assert_eq!(
        sem_a.check_fresh(),
        Err(TemporalError::StaleCalendar {
            have: CalendarVersion::Forecast,
            current: CalendarVersion::Official,
        })
    );
    // ...but leaves semantics derived from CoW-forked clone B fresh and usable.
    assert!(sem_b.check_fresh().is_ok());
    assert_eq!(sem_b.version(), CalendarVersion::Forecast);
    assert_eq!(
        sem_b.trading_date_of(t("2024-01-02T10:00:00")).unwrap(),
        td("2024-01-02")
    );
}

#[test]
fn lane1_calendar_set_assembly_rules_and_order_independence() {
    let mut set = CalendarSet::new();
    // Inserting Publication before Trading must succeed (order-independent).
    set.insert(facts(
        CalendarKind::Publication,
        "CN",
        CalendarVersion::Official,
        vec![CalendarDay {
            date: date("2024-01-02"),
            sessions: vec![],
            tags: vec![],
        }],
    ))
    .unwrap();
    // Building semantics without a Trading slot fails with MissingTradingCalendar.
    assert_eq!(
        CalendarSemantics::new(&set).unwrap_err(),
        TemporalError::MissingTradingCalendar
    );

    // Single-market enforcement.
    assert_eq!(
        set.insert(facts(
            CalendarKind::Trading,
            "US",
            CalendarVersion::Forecast,
            vec![],
        )),
        Err(TemporalError::CalendarMarketMismatch {
            expected: "CN".to_string(),
            actual: "US".to_string(),
        })
    );

    // Insert Forecast trading calendar.
    set.insert(facts(
        CalendarKind::Trading,
        "CN",
        CalendarVersion::Forecast,
        vec![trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        )],
    ))
    .unwrap();

    // Duplicate Forecast is rejected.
    assert_eq!(
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![],
        )),
        Err(TemporalError::DuplicateForecastCalendar {
            kind: CalendarKind::Trading,
            market: "CN".to_string(),
        })
    );

    // Official supersedes Forecast.
    set.insert(facts(
        CalendarKind::Trading,
        "CN",
        CalendarVersion::Official,
        vec![
            trading_day(
                "2024-01-02",
                &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
            ),
            trading_day(
                "2024-01-04",
                &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
            ),
        ],
    ))
    .unwrap();

    // Forecast after Official is rejected as version regression.
    assert_eq!(
        set.insert(facts(
            CalendarKind::Trading,
            "CN",
            CalendarVersion::Forecast,
            vec![],
        )),
        Err(TemporalError::CalendarVersionRegression {
            kind: CalendarKind::Trading,
            market: "CN".to_string(),
        })
    );

    let cal = CalendarSemantics::new(&set).unwrap();
    assert_eq!(cal.market(), "CN");
    assert_eq!(cal.version(), CalendarVersion::Official);
    assert!((cal.periods_per_year(Frequency::D1) - 243.5).abs() < 1e-9);
}

#[test]
fn lane1_dst_switch_day_sessions_zero_alloc_slice() {
    let cal = trading_calendar(vec![trading_day(
        "2024-03-10",
        &[
            ("2024-03-10T09:30:00", "2024-03-10T11:30:00"),
            ("2024-03-10T13:00:00", "2024-03-10T15:00:00"),
        ],
    )]);
    let sessions: &[SessionWindow] = cal.sessions_of(td("2024-03-10"));
    assert_eq!(sessions.len(), 2);
    assert_eq!(sessions[0].open(), t("2024-03-10T09:30:00"));
    assert_eq!(sessions[1].close(), t("2024-03-10T15:00:00"));
    assert!(cal.sessions_of(td("2024-03-11")).is_empty());
}

#[test]
fn calendar_cross_midnight_and_overlapping_sessions_prefix_max() {
    // Futures night session for trading day 2024-01-03 opens on 2024-01-02T21:00:00Z
    // and closes at 2024-01-03T02:30:00Z. Also add an inner overlapping session
    // [2024-01-02T22:00:00Z, 2024-01-02T23:00:00Z) to exercise prefix_max_close backtracking.
    let cal = trading_calendar(vec![
        trading_day(
            "2024-01-03",
            &[
                ("2024-01-02T21:00:00", "2024-01-03T02:30:00"),
                ("2024-01-03T09:00:00", "2024-01-03T15:00:00"),
            ],
        ),
        trading_day(
            "2024-01-02",
            &[
                ("2024-01-02T09:00:00", "2024-01-02T15:00:00"),
                ("2024-01-02T22:00:00", "2024-01-02T23:00:00"),
            ],
        ),
    ]);
    // Inside 2024-01-03 night session on 2024-01-02 evening (before inner session).
    assert_eq!(
        cal.trading_date_of(t("2024-01-02T21:30:00")),
        Ok(td("2024-01-03"))
    );
    // Past inner session close (23:00) but STILL inside outer night session (closes 02:30)!
    // Standard open-only binary search would check only the inner session [22:00, 23:00)
    // and miss the outer [21:00, 02:30); prefix_max_close finds 2024-01-03 accurately.
    assert_eq!(
        cal.trading_date_of(t("2024-01-02T23:30:00")),
        Ok(td("2024-01-03"))
    );
    // Mid-night break between 02:30 and 09:00 on 2024-01-03 falls back to 2024-01-03.
    assert_eq!(
        cal.trading_date_of(t("2024-01-03T04:00:00")),
        Ok(td("2024-01-03"))
    );
    // Before first session and first trading day fails closed.
    assert!(matches!(
        cal.trading_date_of(t("2024-01-01T23:59:59")),
        Err(TemporalError::TimestampBeforeCalendar { .. })
    ));
}

#[test]
fn calendar_empty_and_day_kind_and_unsorted_dedup() {
    let empty = trading_calendar(vec![]);
    assert_eq!(
        empty.trading_date_of(t("2024-01-02T10:00:00")),
        Err(TemporalError::EmptyTradingCalendar)
    );
    assert_eq!(empty.periods_per_year(Frequency::D1), 0.0);

    let cal = trading_calendar(vec![
        CalendarDay {
            date: date("2024-01-04"),
            sessions: vec![(t("2024-01-04T09:30:00"), t("2024-01-04T12:00:00"))],
            tags: vec![DayTag::HalfDay],
        },
        CalendarDay {
            date: date("2024-01-02"),
            sessions: vec![(t("2024-01-02T09:30:00"), t("2024-01-02T15:00:00"))],
            tags: vec![],
        },
        // Duplicate date entry should be deduplicated cleanly (first wins).
        CalendarDay {
            date: date("2024-01-02"),
            sessions: vec![],
            tags: vec![DayTag::Holiday],
        },
        CalendarDay {
            date: date("2024-01-03"),
            sessions: vec![],
            tags: vec![DayTag::Holiday],
        },
        CalendarDay {
            date: date("2024-01-05"),
            sessions: vec![(t("2024-01-05T09:30:00"), t("2024-01-05T15:00:00"))],
            tags: vec![DayTag::ChannelClosed],
        },
    ]);
    assert_eq!(cal.day_kind(td("2024-01-02")), DayKind::FullTrading);
    assert_eq!(cal.day_kind(td("2024-01-03")), DayKind::Closed);
    assert_eq!(cal.day_kind(td("2024-01-04")), DayKind::HalfTrading);
    assert_eq!(cal.day_kind(td("2024-01-05")), DayKind::Closed);
    assert_eq!(cal.day_kind(td("2024-01-06")), DayKind::Closed);
    assert_eq!(
        cal.day_kind(TradingDate::from_days(u64::MAX)),
        DayKind::Closed
    );

    let range = DateRange::new(date("2024-01-01"), date("2024-01-04")).unwrap();
    assert_eq!(
        cal.trading_days_in(range),
        &[td("2024-01-02"), td("2024-01-04")]
    );
}

#[test]
fn lane1_periods_per_year_derived_from_calendar() {
    let two = trading_calendar(vec![
        trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        ),
        trading_day(
            "2024-01-04",
            &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
        ),
    ]);
    let three = trading_calendar(vec![
        trading_day(
            "2024-01-02",
            &[("2024-01-02T09:30:00", "2024-01-02T15:00:00")],
        ),
        trading_day(
            "2024-01-03",
            &[("2024-01-03T09:30:00", "2024-01-03T15:00:00")],
        ),
        trading_day(
            "2024-01-04",
            &[("2024-01-04T09:30:00", "2024-01-04T15:00:00")],
        ),
    ]);
    let p2 = two.periods_per_year(Frequency::D1);
    let p3 = three.periods_per_year(Frequency::D1);
    assert!((p2 - p3).abs() > 0.0);
    assert_ne!(p2, 252.0);
    assert!(three.periods_per_year(Frequency::M5) > 0.0);
    assert_eq!(
        two.periods_per_year(Frequency::Q1),
        three.periods_per_year(Frequency::Q1)
    );
}

#[test]
fn cr201_q1_frequency_guardrail_exception() {
    assert!(
        check_frequency(
            Frequency::Q1,
            Frequency::D1,
            ResampleRule::AsofPrevQuarterV1
        )
        .is_ok()
    );
    for rule in [
        ResampleRule::DownFirst,
        ResampleRule::DownLast,
        ResampleRule::DownMean,
        ResampleRule::DownSum,
        ResampleRule::UpForwardFill,
        ResampleRule::UpForbidden,
    ] {
        assert!(matches!(
            check_frequency(Frequency::Q1, Frequency::D1, rule),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
    }
    for target in [Frequency::W1, Frequency::MN1] {
        assert!(matches!(
            check_frequency(Frequency::Q1, target, ResampleRule::AsofPrevQuarterV1),
            Err(TemporalError::FrequencyGuardrail { .. })
        ));
    }
    assert!(matches!(
        check_frequency(
            Frequency::D1,
            Frequency::Q1,
            ResampleRule::AsofPrevQuarterV1
        ),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));
    assert!(matches!(
        check_frequency(
            Frequency::Q1,
            Frequency::Q1,
            ResampleRule::AsofPrevQuarterV1
        ),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));
    assert!(check_frequency(Frequency::Q1, Frequency::Q1, ResampleRule::DownMean).is_ok());
}

#[test]
fn lane1_boundary_day_belongs_to_research() {
    let cutoff = ResearchCutoff::on(td("2024-01-02"));
    assert!(cutoff.admits_research(t("2024-01-02T23:59:59")));
    assert!(!cutoff.admits_research(t("2024-01-03T00:00:00")));

    let vis = VisibilityCtx::Research(ResearchCtx::new(cutoff, 1));
    assert!(vis.check_query_point(t("2024-01-02T23:59:59")).is_ok());
    assert_eq!(
        vis.check_query_point(t("2024-01-03T00:00:00")),
        Err(TemporalError::QueryPointBeyondCtx {
            at: t("2024-01-03T00:00:00")
        })
    );
}

#[test]
fn lane1_instant_boundary_starts_prod() {
    let cutoff = ResearchCutoff::at(t("2024-01-02T10:00:00"));
    assert!(cutoff.admits_research(t("2024-01-02T09:59:59")));
    assert!(!cutoff.admits_research(t("2024-01-02T10:00:00")));
}

#[test]
fn admits_research_date_date_branch_pointwise() {
    let pairs = [
        ("2024-01-01", "2024-01-02"),
        ("2024-01-02", "2024-01-02"),
        ("2024-01-03", "2024-01-02"),
    ];
    for (td_s, d_s) in pairs {
        let day = td(td_s);
        let bound = td(d_s);
        assert_eq!(
            ResearchCutoff::on(bound).admits_research_date(day),
            day.days() <= bound.days(),
            "{td_s} vs {d_s}"
        );
    }
}

#[test]
fn admits_research_date_instant_midday_and_midnight() {
    let midday = ResearchCutoff::at(t("2024-01-03T12:00:00"));
    let midnight = ResearchCutoff::at(t("2024-01-03T00:00:00"));
    let d_prev = td("2024-01-02");
    let d_cur = td("2024-01-03");
    assert!(midday.admits_research_date(d_prev));
    assert!(!midday.admits_research_date(d_cur));
    assert!(midnight.admits_research_date(d_prev));
    assert!(!midnight.admits_research_date(d_cur));
    assert!(ResearchCutoff::on(d_cur).admits_research_date(d_cur));
}

#[test]
fn admits_research_date_saturating_extremes() {
    let max_cutoff = ResearchCutoff::at(Timestamp::from_micros(u64::MAX));
    for day in [
        TradingDate::from_days(0),
        TradingDate::from_days(20_000),
        TradingDate::from_days(u64::MAX),
    ] {
        assert!(max_cutoff.admits_research_date(day));
    }
    let tiny_cutoff = ResearchCutoff::at(Timestamp::from_micros(1));
    assert!(!tiny_cutoff.admits_research_date(TradingDate::from_days(u64::MAX)));
}

#[test]
fn lane1_guardrail_requires_explicit_rule() {
    assert!(matches!(
        check_frequency(Frequency::M5, Frequency::D1, ResampleRule::UpForwardFill),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));
    assert!(check_frequency(Frequency::M5, Frequency::D1, ResampleRule::DownLast).is_ok());
    assert!(matches!(
        check_frequency(Frequency::D1, Frequency::M5, ResampleRule::UpForbidden),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));
    assert!(check_frequency(Frequency::D1, Frequency::M5, ResampleRule::UpForwardFill).is_ok());
    assert!(check_frequency(Frequency::M5, Frequency::M5, ResampleRule::DownMean).is_ok());
}

#[test]
fn frequency_h8_period_guardrail_and_annualization() {
    assert_eq!(Frequency::H8.period_micros(), Some(28_800_000_000));
    assert!(check_frequency(Frequency::H1, Frequency::H8, ResampleRule::DownLast).is_ok());
    assert!(check_frequency(Frequency::H8, Frequency::D1, ResampleRule::DownMean).is_ok());
    assert!(check_frequency(Frequency::D1, Frequency::H8, ResampleRule::UpForwardFill).is_ok());
    assert!(matches!(
        check_frequency(Frequency::H8, Frequency::D1, ResampleRule::UpForwardFill),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));
    assert!(matches!(
        check_frequency(Frequency::D1, Frequency::H8, ResampleRule::UpForbidden),
        Err(TemporalError::FrequencyGuardrail { .. })
    ));

    let cal = trading_calendar(vec![
        trading_day(
            "2024-01-01",
            &[("2024-01-01T00:00:00", "2024-01-02T00:00:00")],
        ),
        trading_day(
            "2024-01-02",
            &[("2024-01-02T00:00:00", "2024-01-03T00:00:00")],
        ),
    ]);
    let ppy = cal.periods_per_year(Frequency::H8);
    assert!((ppy - 1095.75).abs() < 1e-9, "ppy={ppy}");
}

#[test]
fn lane1_frozen_and_system_clock() {
    let ts = t("2024-01-02T10:00:00");
    let frozen = FrozenClock::new(ts);
    assert_eq!(frozen.now(), ts);
    let sys = SystemClock::new();
    assert!(sys.now().micros() > 0);
}

#[test]
fn primitive_conversions_and_epoch_overflow_guards() {
    // Pre-1970 rejected without underflow.
    assert!(Date::from_civil(1969, 12, 31).is_none());
    assert!(Date::from_civil(1900, 1, 1).is_none());
    assert_eq!(Date::from_civil(1970, 1, 1), Some(Date::from_days(0)));
    assert!(Date::from_civil(2024, 2, 30).is_none());
    assert!(Date::from_civil(2024, 13, 1).is_none());

    // add_days edge cases.
    let epoch = Date::from_days(0);
    assert_eq!(epoch.add_days(0), Some(epoch));
    assert_eq!(epoch.add_days(-1), None);
    assert_eq!(epoch.add_days(i64::MIN), None);
    assert_eq!(epoch.add_days(i64::MAX), None);
    assert_eq!(
        epoch.add_days(i64::from(u32::MAX)),
        Some(Date::from_days(u32::MAX))
    );
    assert_eq!(Date::from_days(u32::MAX).add_days(1), None);

    // TryFrom<Date> for NaiveDate overflow -> Err(DateOutOfRange), zero panic.
    assert_eq!(
        NaiveDate::try_from(Date::from_days(u32::MAX)),
        Err(TemporalError::DateOutOfRange {
            days: u64::from(u32::MAX)
        })
    );
    let leap = date("2024-02-29");
    let nd = NaiveDate::try_from(leap).unwrap();
    assert_eq!(nd, NaiveDate::from_ymd_opt(2024, 2, 29).unwrap());
    assert_eq!(Date::try_from(nd), Ok(leap));

    // TryFrom<NaiveDate> for Date pre-1970 -> Err(DateBeforeEpoch).
    let pre = NaiveDate::from_ymd_opt(1969, 12, 31).unwrap();
    assert_eq!(Date::try_from(pre), Err(TemporalError::DateBeforeEpoch));

    // Lossless Date -> TradingDate and checked TradingDate -> Date.
    let td_leap = TradingDate::from(leap);
    assert_eq!(Date::try_from(td_leap), Ok(leap));
    let huge_td = TradingDate::from_days(u64::from(u32::MAX) + 1);
    assert_eq!(
        Date::try_from(huge_td),
        Err(TemporalError::DateOutOfRange {
            days: u64::from(u32::MAX) + 1
        })
    );

    // SessionWindow & DateRange invariants.
    let open = t("2024-01-02T09:30:00");
    let close = t("2024-01-02T11:30:00");
    let sw = SessionWindow::new(open, close).unwrap();
    assert_eq!(sw.open(), open);
    assert_eq!(sw.close(), close);
    assert!(SessionWindow::new(open, open).is_none());
    assert!(SessionWindow::new(close, open).is_none());

    let dr = DateRange::new(date("2024-01-02"), date("2024-01-02")).unwrap();
    assert_eq!(dr.start(), date("2024-01-02"));
    assert_eq!(dr.end(), date("2024-01-02"));
    assert!(DateRange::new(date("2024-01-03"), date("2024-01-02")).is_none());

    // quarter_ends_in does not panic on out-of-range Date.
    let huge_range = DateRange::new(Date::from_days(u32::MAX), Date::from_days(u32::MAX)).unwrap();
    assert!(quarter_ends_in(huge_range).is_empty());

    // Duration & Timestamp arithmetic.
    let d = Duration::from_micros(123_456);
    assert_eq!(d.micros(), 123_456);
    assert_eq!(
        open.checked_add(d),
        Some(Timestamp::from_micros(open.micros() + 123_456))
    );
    assert_eq!(
        close.duration_since(open),
        Duration::from_micros(7_200_000_000)
    );
    assert_eq!(open.duration_since(close), Duration::from_micros(0));
}

#[test]
fn market_tz_projection_and_bounds() {
    assert_eq!(MarketTz::Utc.offset_seconds(), Ok(0));
    assert_eq!(MarketTz::AsiaShanghai.offset_seconds(), Ok(28_800));
    assert_eq!(MarketTz::FixedOffsetMinutes(0).offset_seconds(), Ok(0));
    assert_eq!(
        MarketTz::FixedOffsetMinutes(1439).offset_seconds(),
        Ok(1439 * 60)
    );
    assert_eq!(
        MarketTz::FixedOffsetMinutes(-1439).offset_seconds(),
        Ok(-1439 * 60)
    );
    for invalid in [-1440, 1440, i32::MIN, i32::MAX] {
        assert_eq!(
            MarketTz::FixedOffsetMinutes(invalid).offset_seconds(),
            Err(TemporalError::InvalidTimezoneOffset {
                offset_minutes: invalid
            })
        );
    }

    // 2024-01-02T16:00:00Z is 2024-01-02 in UTC and 2024-01-03 00:00:00 in Asia/Shanghai.
    let rollover = t("2024-01-02T16:00:00");
    assert_eq!(rollover.date_in(MarketTz::Utc), Ok(date("2024-01-02")));
    assert_eq!(
        rollover.date_in(MarketTz::AsiaShanghai),
        Ok(date("2024-01-03"))
    );
    assert_eq!(
        rollover.trading_date_in(MarketTz::AsiaShanghai),
        Ok(td("2024-01-03"))
    );
    // Negative offset pushing 1970-01-01T00:00:00Z into 1969-12-31 fails closed.
    let epoch = Timestamp::from_micros(0);
    assert_eq!(
        epoch.date_in(MarketTz::FixedOffsetMinutes(-60)),
        Err(TemporalError::TimestampOutOfRange { at: epoch })
    );
    // Out-of-chrono-range timestamp fails closed.
    let huge = Timestamp::from_micros(u64::MAX);
    assert_eq!(
        huge.date_in(MarketTz::Utc),
        Err(TemporalError::TimestampOutOfRange { at: huge })
    );
}

#[test]
fn temporal_error_display_is_human_readable() {
    let sample_ts = t("2024-01-02T10:00:00");
    let sample_td = td("2024-01-02");
    let all_errors = [
        TemporalError::QueryPointBeyondCtx { at: sample_ts },
        TemporalError::WatermarkRegression {
            water: sample_ts,
            attempted: Timestamp::from_micros(0),
        },
        TemporalError::FrequencyGuardrail {
            from: Frequency::D1,
            to: Frequency::M5,
        },
        TemporalError::InvalidTimezoneOffset {
            offset_minutes: 1440,
        },
        TemporalError::TimestampOutOfRange { at: sample_ts },
        TemporalError::DateOutOfRange { days: u64::MAX },
        TemporalError::DateBeforeEpoch,
        TemporalError::CalendarMarketMismatch {
            expected: "CN".into(),
            actual: "US".into(),
        },
        TemporalError::DuplicateForecastCalendar {
            kind: CalendarKind::Trading,
            market: "CN".into(),
        },
        TemporalError::CalendarVersionRegression {
            kind: CalendarKind::Trading,
            market: "CN".into(),
        },
        TemporalError::MissingTradingCalendar,
        TemporalError::EmptyTradingCalendar,
        TemporalError::TimestampBeforeCalendar {
            at: sample_ts,
            first_day: sample_td,
        },
        TemporalError::StaleCalendar {
            have: CalendarVersion::Forecast,
            current: CalendarVersion::Official,
        },
    ];
    for err in all_errors {
        let display = err.to_string();
        let debug = format!("{err:?}");
        assert!(!display.is_empty());
        assert_ne!(display, debug, "Display must not delegate to Debug");
    }
}

#[test]
fn lane1_visibility_ctx_family_and_pseudo_prod_monotonic() {
    let rc = ResearchCtx::new(ResearchCutoff::at(t("2024-06-30T00:00:00")), 3);
    assert_eq!(rc.cutoff(), ResearchCutoff::at(t("2024-06-30T00:00:00")));
    assert_eq!(rc.generation(), 3);

    let mut ctx = PseudoProdCtx::starting_at(t("2024-07-01T00:00:00"));
    ctx.advance(t("2024-07-01T00:00:00")).unwrap();
    ctx.advance(t("2024-07-02T00:00:00")).unwrap();
    assert_eq!(ctx.water(), t("2024-07-02T00:00:00"));
    assert_eq!(
        ctx.advance(t("2024-07-01T00:00:00")),
        Err(TemporalError::WatermarkRegression {
            water: t("2024-07-02T00:00:00"),
            attempted: t("2024-07-01T00:00:00"),
        })
    );
    assert_eq!(ctx.water(), t("2024-07-02T00:00:00"));
}

fn q1_calendar() -> CalendarSemantics {
    trading_calendar(
        ["2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06"]
            .into_iter()
            .map(|s| {
                trading_day(
                    s,
                    &[
                        (&format!("{s}T09:30:00"), &format!("{s}T11:30:00")),
                        (&format!("{s}T13:00:00"), &format!("{s}T15:00:00")),
                    ],
                )
            })
            .collect(),
    )
}

#[test]
fn q1_admitted_trading_day_respects_cutoff_and_watermark() {
    let cal = q1_calendar();
    let day_cutoff = |s| VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(td(s)), 0));
    assert_eq!(
        cal.admitted_trading_day(day_cutoff("2024-04-27")),
        Some(td("2024-04-26"))
    );
    assert_eq!(
        cal.admitted_trading_day(day_cutoff("2024-04-29")),
        Some(td("2024-04-29"))
    );
    assert_eq!(
        cal.admitted_trading_day(day_cutoff("2024-05-06")),
        Some(td("2024-05-06"))
    );
    assert_eq!(cal.admitted_trading_day(day_cutoff("2024-04-01")), None);

    let instant = |s| VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::at(t(s)), 0));
    assert_eq!(
        cal.admitted_trading_day(instant("2024-04-29T10:00:00")),
        Some(td("2024-04-26"))
    );
    assert_eq!(
        cal.admitted_trading_day(instant("2024-04-29T23:59:59")),
        Some(td("2024-04-26"))
    );
    assert_eq!(
        cal.admitted_trading_day(instant("2024-04-30T00:00:00")),
        Some(td("2024-04-29"))
    );
    assert_eq!(cal.admitted_trading_day(VisibilityCtx::Prod(ProdCtx)), None);

    let water = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-04-30T12:00:00")));
    assert_eq!(cal.admitted_trading_day(water), Some(td("2024-04-29")));
    let after_close =
        VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-01T00:00:00")));
    assert_eq!(
        cal.admitted_trading_day(after_close),
        Some(td("2024-04-30"))
    );
}

#[test]
fn q1_quarter_ends_are_calendar_boundaries() {
    let range = |start, end| DateRange::new(date(start), date(end)).unwrap();
    assert_eq!(
        quarter_ends_in(range("2023-12-30", "2024-04-01")),
        vec![date("2023-12-31"), date("2024-03-31")]
    );
    assert_eq!(
        quarter_ends_in(range("2024-01-01", "2024-12-31")),
        vec![
            date("2024-03-31"),
            date("2024-06-30"),
            date("2024-09-30"),
            date("2024-12-31"),
        ]
    );
    assert_eq!(
        quarter_ends_in(range("2024-06-30", "2024-06-30")),
        vec![date("2024-06-30")]
    );
    assert!(quarter_ends_in(range("2024-01-01", "2024-01-02")).is_empty());
    assert!(quarter_ends_in(range("2024-04-01", "2024-06-29")).is_empty());
}

#[test]
fn field_arrival_admits_in_session_across_all_lanes() {
    let day = td("2024-05-06");
    let next_day = td("2024-05-07");
    let session = SessionWindow::new(t("2024-05-06T01:30:00"), t("2024-05-06T07:00:00")).unwrap();

    let pp_pre = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T01:00:00")));
    assert!(!pp_pre.admits_field_in_session(day, FieldArrival::PreOpen, session, None));
    assert!(pp_pre.admits_field_in_session(
        day,
        FieldArrival::PreOpen,
        session,
        Some(t("2024-05-06T00:45:00")),
    ));

    let pp_mid = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T03:00:00")));
    assert!(pp_mid.admits_field_in_session(day, FieldArrival::PreOpen, session, None));
    assert!(pp_mid.admits_field_in_session(
        day,
        FieldArrival::Intraday,
        session,
        Some(t("2024-05-06T02:30:00")),
    ));
    assert!(!pp_mid.admits_field_in_session(
        day,
        FieldArrival::Intraday,
        session,
        Some(t("2024-05-06T03:01:00")),
    ));
    assert!(!pp_mid.admits_field_in_session(day, FieldArrival::Intraday, session, None));
    assert!(!pp_mid.admits_field_in_session(
        day,
        FieldArrival::PostClose,
        session,
        Some(t("2024-05-06T02:00:00")),
    ));

    let pp_close = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(t("2024-05-06T07:00:00")));
    assert!(pp_close.admits_field_in_session(day, FieldArrival::PostClose, session, None));

    let res_date = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(day), 1));
    assert!(res_date.admits_field_in_session(day, FieldArrival::PostClose, session, None));
    assert!(!res_date.admits_field_in_session(next_day, FieldArrival::PreOpen, session, None));

    let res_inst = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(t("2024-05-06T07:00:00")),
        1,
    ));
    assert!(res_inst.admits_field_in_session(day, FieldArrival::PreOpen, session, None));
    assert!(!res_inst.admits_field_in_session(day, FieldArrival::PostClose, session, None));

    let res_inst_after = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(t("2024-05-06T07:00:01")),
        1,
    ));
    assert!(res_inst_after.admits_field_in_session(day, FieldArrival::PostClose, session, None));

    let prod = VisibilityCtx::Prod(ProdCtx);
    for arrival in [
        FieldArrival::PreOpen,
        FieldArrival::Intraday,
        FieldArrival::PostClose,
    ] {
        assert!(prod.admits_field_in_session(next_day, arrival, session, None));
    }

    assert_eq!(
        serde_json::to_string(&FieldArrival::PreOpen).unwrap(),
        "\"pre_open\""
    );
    assert_eq!(
        serde_json::to_string(&FieldArrival::PostClose).unwrap(),
        "\"post_close\""
    );
}
