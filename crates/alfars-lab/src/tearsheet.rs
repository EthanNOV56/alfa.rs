//! Zero-dependency pure-Rust factor tearsheet renderer (SVG + offline interactive HTML).
//!
//! Renders a publication-grade 3-panel factor diagnostic tearsheet matching
//! standard quant research conventions:
//!   1. Top panel:    Cumulative `H`-day RankIC curve with Peak/Trough markers,
//!                    top-left legend, and top-right amber Statistical Metrics card.
//!   2. Middle panel: Daily RankIC bar chart + italic summary footer strip.
//!   3. Bottom panel: Grouped Cumulative Net Value (`Decile 1..N`) in a smooth
//!                    diverging palette (deep navy -> teal -> yellow -> coral-red)
//!                    with an outer right legend card.
//!
//! All coordinates, tick formatting, sign inversion, and SVG/HTML escaping live
//! strictly in Rust so Jupyter notebooks (`_repr_svg_()` / `_repr_html_()`) and
//! batch reports require zero `matplotlib` or external JS CDN dependencies.

use std::fmt::Write as _;

use chrono::NaiveDate;

use super::error::LabError;

const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// Rendering parameters for `render_quantile_tearsheet_*`.
#[derive(Debug, Clone)]
pub struct TearsheetOptions {
    pub title: Option<String>,
    pub ic_source: String,
    pub invert: bool,
    pub oos_start: Option<String>,
    pub width: u32,
    pub height: u32,
}

impl Default for TearsheetOptions {
    fn default() -> Self {
        Self {
            title: None,
            ic_source: "vwap".to_string(),
            invert: false,
            oos_start: None,
            width: 1200,
            height: 1060,
        }
    }
}

/// Extracted time-series payload required to render a 3-panel quantile tearsheet.
#[derive(Debug, Clone)]
pub struct TearsheetData {
    pub horizon: usize,
    pub ic_dates: Vec<String>,
    pub daily_ic: Vec<f64>,
    pub nav_dates: Vec<String>,
    pub deciles: Vec<(String, Vec<f64>)>,
}

#[derive(Debug, Clone, Copy)]
struct PanelRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone)]
struct PreparedSeries {
    ic_dates: Vec<String>,
    ic_days: Vec<i64>,
    daily_ic: Vec<f64>,
    cum_ic: Vec<f64>,
    mean_ic: f64,
    std_ic: f64,
    ann_icir: f64,
    pos_ratio: f64,
    peak_idx: usize,
    trough_idx: usize,
    nav_dates: Vec<String>,
    nav_days: Vec<i64>,
    deciles: Vec<(String, Vec<f64>)>,
    x_min_day: f64,
    x_max_day: f64,
    oos_day: Option<f64>,
    horizon: usize,
    inverted: bool,
}

fn parse_ymd_days(s: &str) -> Result<i64, LabError> {
    let d = NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d")
        .map_err(|e| LabError::Internal(format!("tearsheet invalid ISO date {s:?}: {e}")))?;
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("unix epoch valid");
    Ok((d - epoch).num_days())
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Smooth RdYlBu / Spectral diverging palette matching the reference 10-decile chart
/// (deep navy -> steel blue -> teal -> seafoam -> mint -> lime -> warm yellow ->
/// amber -> coral -> rose-red). Linearly interpolates for any group count `n >= 2`.
fn decile_color(idx: usize, total: usize) -> String {
    const STOPS: [(f64, f64, f64); 10] = [
        (59.0, 76.0, 139.0),   // Decile 1  (#3b4c8b)
        (94.0, 143.0, 194.0),  // Decile 2  (#5e8fc2)
        (108.0, 174.0, 186.0), // Decile 3  (#6caeba)
        (124.0, 196.0, 168.0), // Decile 4  (#7cc4a8)
        (154.0, 214.0, 152.0), // Decile 5  (#9ad698)
        (206.0, 231.0, 140.0), // Decile 6  (#cee78c)
        (246.0, 226.0, 125.0), // Decile 7  (#f6e27d)
        (240.0, 178.0, 102.0), // Decile 8  (#f0b266)
        (228.0, 138.0, 92.0),  // Decile 9  (#e48a5c)
        (214.0, 106.0, 114.0), // Decile 10 (#d66a72)
    ];
    let t = if total <= 1 {
        0.5
    } else {
        (idx as f64) / ((total - 1) as f64)
    };
    let pos = t * ((STOPS.len() - 1) as f64);
    let lo = (pos.floor() as usize).min(STOPS.len() - 1);
    let hi = (lo + 1).min(STOPS.len() - 1);
    let frac = pos - (lo as f64);
    let r = (STOPS[lo].0 + frac * (STOPS[hi].0 - STOPS[lo].0)).round() as u8;
    let g = (STOPS[lo].1 + frac * (STOPS[hi].1 - STOPS[lo].1)).round() as u8;
    let b = (STOPS[lo].2 + frac * (STOPS[hi].2 - STOPS[lo].2)).round() as u8;
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Generate clean human-friendly axis ticks in `[min_v, max_v]`.
fn nice_ticks(min_v: f64, max_v: f64, target_count: usize) -> (f64, f64, Vec<f64>, usize) {
    let mut lo = min_v;
    let mut hi = max_v;
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    if (hi - lo).abs() < 1e-12 {
        let pad = if lo.abs() > 1e-6 { lo.abs() * 0.1 } else { 1.0 };
        lo -= pad;
        hi += pad;
    }
    let range = hi - lo;
    let rough_step = range / (target_count.max(2) as f64);
    let exp = rough_step.log10().floor();
    let mag = 10.0_f64.powf(exp);
    let norm = rough_step / mag;
    let nice_norm = if norm <= 1.2 {
        1.0
    } else if norm <= 2.2 {
        2.0
    } else if norm <= 3.0 {
        2.5
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    let step = nice_norm * mag;
    let decimals = if step >= 1.0 {
        0
    } else {
        ((-step.log10()).ceil().max(0.0) as usize).min(4)
    };
    let start = (lo / step).floor() * step;
    let end = (hi / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut v = start;
    let max_iters = 64usize;
    for _ in 0..max_iters {
        if v > end + step * 1e-6 {
            break;
        }
        let clean = if v.abs() < step * 1e-9 { 0.0 } else { v };
        ticks.push(clean);
        v += step;
    }
    (start, end, ticks, decimals)
}

fn year_ticks(x_min_day: f64, x_max_day: f64) -> Vec<(f64, String)> {
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("unix epoch valid");
    let d0 = epoch + chrono::Duration::days(x_min_day.floor() as i64);
    let d1 = epoch + chrono::Duration::days(x_max_day.ceil() as i64);
    let y0 = chrono::Datelike::year(&d0);
    let y1 = chrono::Datelike::year(&d1);
    let span_years = (y1 - y0).max(0);
    let step = if span_years <= 5 {
        1
    } else if span_years <= 14 {
        2
    } else if span_years <= 25 {
        3
    } else {
        5
    };
    let first_year = if y0 % step == 0 {
        y0
    } else {
        y0 + (step - (y0 % step).rem_euclid(step))
    };
    let mut out = Vec::new();
    let mut y = first_year;
    while y <= y1 + 1 {
        if let Some(jan1) = NaiveDate::from_ymd_opt(y, 1, 1) {
            let day = (jan1 - epoch).num_days() as f64;
            if day >= x_min_day - 15.0 && day <= x_max_day + 15.0 {
                out.push((day, format!("{y}")));
            }
        }
        y += step;
    }
    if out.is_empty() {
        out.push((x_min_day, d0.format("%Y-%m").to_string()));
        if x_max_day > x_min_day {
            out.push((x_max_day, d1.format("%Y-%m").to_string()));
        }
    }
    out
}

fn prepare_series(
    data: &TearsheetData,
    opts: &TearsheetOptions,
) -> Result<PreparedSeries, LabError> {
    if data.ic_dates.len() != data.daily_ic.len() || data.ic_dates.is_empty() {
        return Err(LabError::Internal(
            "tearsheet requires non-empty matching ic_dates and daily_ic (call backtest_quantiles with return_series=True)".into(),
        ));
    }
    if data.nav_dates.is_empty() || data.deciles.is_empty() {
        return Err(LabError::Internal(
            "tearsheet requires non-empty nav_dates and decile NAV series (call backtest_quantiles with return_series=True)".into(),
        ));
    }
    for (name, nav) in &data.deciles {
        if nav.len() != data.nav_dates.len() {
            return Err(LabError::Internal(format!(
                "tearsheet decile {name} length ({}) does not match series_dates ({})",
                nav.len(),
                data.nav_dates.len()
            )));
        }
    }

    let sign = if opts.invert { -1.0 } else { 1.0 };
    let mut ic_dates = Vec::with_capacity(data.ic_dates.len());
    let mut ic_days = Vec::with_capacity(data.ic_dates.len());
    let mut daily_ic = Vec::with_capacity(data.daily_ic.len());
    let mut cum_ic = Vec::with_capacity(data.daily_ic.len());
    let mut running = 0.0_f64;
    for (d, &ic) in data.ic_dates.iter().zip(&data.daily_ic) {
        if !ic.is_finite() {
            continue;
        }
        let day = parse_ymd_days(d)?;
        let val = sign * ic;
        running += val;
        ic_dates.push(d.clone());
        ic_days.push(day);
        daily_ic.push(val);
        cum_ic.push(running);
    }
    if ic_dates.is_empty() {
        return Err(LabError::Internal(
            "tearsheet found no finite daily IC observations".into(),
        ));
    }

    let n = daily_ic.len();
    let mean_ic = daily_ic.iter().sum::<f64>() / (n as f64);
    let std_ic = if n > 1 {
        let var = daily_ic.iter().map(|&x| (x - mean_ic).powi(2)).sum::<f64>() / ((n - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };
    let h = data.horizon.max(1);
    let ann_icir = if std_ic > 1e-12 {
        mean_ic / std_ic * (TRADING_DAYS_PER_YEAR / (h as f64)).sqrt()
    } else {
        0.0
    };
    let pos_ratio = (daily_ic.iter().filter(|&&x| x > 0.0).count() as f64) / (n as f64);

    let mut peak_idx = 0usize;
    let mut trough_idx = 0usize;
    for i in 1..cum_ic.len() {
        if cum_ic[i] > cum_ic[peak_idx] {
            peak_idx = i;
        }
        if cum_ic[i] < cum_ic[trough_idx] {
            trough_idx = i;
        }
    }

    let nav_days: Vec<i64> = data
        .nav_dates
        .iter()
        .map(|d| parse_ymd_days(d))
        .collect::<Result<Vec<_>, _>>()?;

    // When `invert == true`, reverse decile order and relabel Decile 1..N so
    // Decile N represents the top bucket of the inverted factor.
    let mut deciles: Vec<(String, Vec<f64>)> = Vec::with_capacity(data.deciles.len());
    let total_g = data.deciles.len();
    if opts.invert {
        for (new_idx, (_, nav)) in data.deciles.iter().rev().enumerate() {
            deciles.push((format!("Decile {}", new_idx + 1), nav.clone()));
        }
    } else {
        for (idx, (_, nav)) in data.deciles.iter().enumerate() {
            deciles.push((format!("Decile {}", idx + 1), nav.clone()));
        }
    }
    let _ = total_g;

    let (Some(&ic_first), Some(&ic_last), Some(&nav_first), Some(&nav_last)) = (
        ic_days.first(),
        ic_days.last(),
        nav_days.first(),
        nav_days.last(),
    ) else {
        return Err(LabError::Internal(
            "empty ic_days or nav_days in tearsheet".into(),
        ));
    };
    let raw_min = ic_first.min(nav_first) as f64;
    let raw_max = ic_last.max(nav_last) as f64;
    let span = (raw_max - raw_min).max(1.0);
    let pad = span * 0.018;
    let x_min_day = raw_min - pad;
    let x_max_day = raw_max + pad;

    let oos_day = match &opts.oos_start {
        Some(s) if !s.trim().is_empty() => {
            let d = parse_ymd_days(s)? as f64;
            if d >= raw_min && d <= raw_max {
                Some(d)
            } else {
                None
            }
        }
        _ => None,
    };

    Ok(PreparedSeries {
        ic_dates,
        ic_days,
        daily_ic,
        cum_ic,
        mean_ic,
        std_ic,
        ann_icir,
        pos_ratio,
        peak_idx,
        trough_idx,
        nav_dates: data.nav_dates.clone(),
        nav_days,
        deciles,
        x_min_day,
        x_max_day,
        oos_day,
        horizon: data.horizon.max(1),
        inverted: opts.invert,
    })
}

fn map_x(day: f64, x_min: f64, x_max: f64, rect: PanelRect) -> f64 {
    rect.x + ((day - x_min) / (x_max - x_min).max(1e-9)) * rect.w
}

fn map_y(val: f64, y_min: f64, y_max: f64, rect: PanelRect) -> f64 {
    rect.y + rect.h - ((val - y_min) / (y_max - y_min).max(1e-12)) * rect.h
}

fn render_svg_inner(
    prep: &PreparedSeries,
    opts: &TearsheetOptions,
    id_prefix: Option<&str>,
) -> (String, PanelRect, PanelRect, PanelRect) {
    let width = f64::from(opts.width.max(640));
    let height = f64::from(opts.height.max(540));

    let pad_left = 72.0;
    let pad_right_top = 24.0;
    let legend_w = 122.0;
    let pad_right_bot = legend_w + 30.0;

    let top_rect = PanelRect {
        x: pad_left,
        y: 44.0,
        w: width - pad_left - pad_right_top,
        h: (height * 0.275).round(),
    };
    let mid_rect = PanelRect {
        x: pad_left,
        y: top_rect.y + top_rect.h + 44.0,
        w: width - pad_left - pad_right_top,
        h: (height * 0.175).round(),
    };
    let bot_rect = PanelRect {
        x: pad_left,
        y: mid_rect.y + mid_rect.h + 88.0,
        w: width - pad_left - pad_right_bot,
        h: (height - (mid_rect.y + mid_rect.h + 88.0) - 54.0).max(160.0),
    };

    let mut s = String::with_capacity(64 * 1024);
    let svg_id_attr = match id_prefix {
        Some(id) => format!(" id=\"{id}-svg\""),
        None => String::new(),
    };
    let _ = write!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\"{svg_id_attr} viewBox=\"0 0 {w} {h}\" width=\"100%\" style=\"max-width:{w}px;height:auto;display:block;background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;\">",
        w = width as u32,
        h = height as u32,
    );
    s.push_str("<rect x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>");

    // Clip paths for each plot area
    let pfx = id_prefix.unwrap_or("af");
    let _ = write!(
        s,
        "<defs>\
         <clipPath id=\"{pfx}-clip-top\"><rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/></clipPath>\
         <clipPath id=\"{pfx}-clip-mid\"><rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/></clipPath>\
         <clipPath id=\"{pfx}-clip-bot\"><rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/></clipPath>\
         </defs>",
        top_rect.x,
        top_rect.y,
        top_rect.w,
        top_rect.h,
        mid_rect.x,
        mid_rect.y,
        mid_rect.w,
        mid_rect.h,
        bot_rect.x,
        bot_rect.y,
        bot_rect.w,
        bot_rect.h,
    );

    let x_ticks = year_ticks(prep.x_min_day, prep.x_max_day);

    // -----------------------------------------------------------------------
    // 1. TOP PANEL: Factor Cumulative H-days RankIC
    // -----------------------------------------------------------------------
    let default_title = if prep.horizon == 1 {
        "Factor Cumulative 1-day RankIC".to_string()
    } else {
        format!("Factor Cumulative {}-days RankIC", prep.horizon)
    };
    let raw_title = opts.title.as_deref().unwrap_or(&default_title);
    let display_title = if prep.inverted {
        format!("{raw_title} (Inverted)")
    } else {
        raw_title.to_string()
    };
    let _ = write!(
        s,
        "<text x=\"{:.1}\" y=\"28\" text-anchor=\"middle\" font-size=\"17.5\" font-weight=\"700\" fill=\"#2c3e50\">{}</text>",
        top_rect.x + top_rect.w * 0.5,
        xml_escape(&display_title),
    );

    let mut cum_min = 0.0_f64;
    let mut cum_max = 0.0_f64;
    for &v in &prep.cum_ic {
        if v < cum_min {
            cum_min = v;
        }
        if v > cum_max {
            cum_max = v;
        }
    }
    let cum_span = (cum_max - cum_min).max(1e-6);
    let peak_in_right = (prep.peak_idx as f64) > (prep.cum_ic.len() as f64) * 0.68;
    let top_headroom = if peak_in_right { 0.14 } else { 0.08 };
    let (top_y_min, top_y_max, top_y_ticks, top_y_dec) = nice_ticks(
        cum_min - cum_span * 0.06,
        cum_max + cum_span * top_headroom,
        7,
    );

    // Frame + Grid
    let _ = write!(
        s,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#ffffff\" stroke=\"#d5dbe3\" stroke-width=\"1\"/>",
        top_rect.x, top_rect.y, top_rect.w, top_rect.h
    );
    for &yv in &top_y_ticks {
        let py = map_y(yv, top_y_min, top_y_max, top_rect);
        if py >= top_rect.y - 0.5 && py <= top_rect.y + top_rect.h + 0.5 {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
                top_rect.x,
                py,
                top_rect.x + top_rect.w,
                py
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11\" fill=\"#4a5568\">{:.*}</text>",
                top_rect.x - 8.0,
                py + 3.8,
                top_y_dec,
                yv
            );
        }
    }
    for (day, label) in &x_ticks {
        let px = map_x(*day, prep.x_min_day, prep.x_max_day, top_rect);
        if px >= top_rect.x && px <= top_rect.x + top_rect.w {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
                px,
                top_rect.y,
                px,
                top_rect.y + top_rect.h
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11\" fill=\"#4a5568\" transform=\"rotate(-35 {:.1} {:.1})\">{}</text>",
                px + 4.0,
                top_rect.y + top_rect.h + 15.0,
                px + 4.0,
                top_rect.y + top_rect.h + 15.0,
                xml_escape(label)
            );
        }
    }

    // Zero baseline
    if top_y_min <= 0.0 && top_y_max >= 0.0 {
        let y0 = map_y(0.0, top_y_min, top_y_max, top_rect);
        let _ = write!(
            s,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#9aa5b1\" stroke-width=\"1.1\" stroke-dasharray=\"4,3\"/>",
            top_rect.x,
            y0,
            top_rect.x + top_rect.w,
            y0
        );
    }

    // Optional OOS vertical split line
    if let Some(oos_d) = prep.oos_day {
        let ox = map_x(oos_d, prep.x_min_day, prep.x_max_day, top_rect);
        let _ = write!(
            s,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#7f8c8d\" stroke-width=\"1.2\" stroke-dasharray=\"5,4\"/>\
             <rect x=\"{:.1}\" y=\"{:.1}\" width=\"36\" height=\"16\" rx=\"3\" fill=\"#f1f5f9\" stroke=\"#cbd5e1\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"10\" font-weight=\"600\" fill=\"#475569\">OOS</text>",
            ox,
            top_rect.y,
            ox,
            top_rect.y + top_rect.h,
            ox + 4.0,
            top_rect.y + top_rect.h - 22.0,
            ox + 22.0,
            top_rect.y + top_rect.h - 10.5,
        );
    }

    // Cumulative RankIC path
    let mut path_d = String::with_capacity(prep.cum_ic.len() * 14);
    for (idx, (&day, &val)) in prep.ic_days.iter().zip(&prep.cum_ic).enumerate() {
        let px = map_x(day as f64, prep.x_min_day, prep.x_max_day, top_rect);
        let py = map_y(val, top_y_min, top_y_max, top_rect);
        let cmd = if idx == 0 { 'M' } else { 'L' };
        let _ = write!(path_d, "{cmd}{px:.2},{py:.2}");
    }
    let _ = write!(
        s,
        "<path d=\"{path_d}\" fill=\"none\" stroke=\"#2c3e50\" stroke-width=\"2.0\" stroke-linejoin=\"round\" clip-path=\"url(#{pfx}-clip-top)\"/>"
    );

    // Peak and Trough dots
    let peak_x = map_x(
        prep.ic_days[prep.peak_idx] as f64,
        prep.x_min_day,
        prep.x_max_day,
        top_rect,
    );
    let peak_y = map_y(prep.cum_ic[prep.peak_idx], top_y_min, top_y_max, top_rect);
    let trough_x = map_x(
        prep.ic_days[prep.trough_idx] as f64,
        prep.x_min_day,
        prep.x_max_day,
        top_rect,
    );
    let trough_y = map_y(prep.cum_ic[prep.trough_idx], top_y_min, top_y_max, top_rect);
    let _ = write!(
        s,
        "<circle cx=\"{peak_x:.2}\" cy=\"{peak_y:.2}\" r=\"5.5\" fill=\"#e74c3c\" stroke=\"#ffffff\" stroke-width=\"1.4\"/>\
         <circle cx=\"{trough_x:.2}\" cy=\"{trough_y:.2}\" r=\"5.5\" fill=\"#3498db\" stroke=\"#ffffff\" stroke-width=\"1.4\"/>"
    );

    // Top-left legend box
    let leg_x = top_rect.x + 10.0;
    let leg_y = top_rect.y + 8.0;
    let leg_w = 248.0;
    let leg_h = 64.0;
    let _ = write!(
        s,
        "<rect x=\"{leg_x:.1}\" y=\"{leg_y:.1}\" width=\"{leg_w:.1}\" height=\"{leg_h:.1}\" rx=\"4\" fill=\"#ffffff\" fill-opacity=\"0.92\" stroke=\"#dce2ea\"/>\
         <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#2c3e50\" stroke-width=\"2.2\"/>\
         <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11.5\" fill=\"#2c3e50\">Cumulative RankIC (Mean IC={:.4})</text>\
         <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\" fill=\"#e74c3c\"/>\
         <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11.5\" fill=\"#2c3e50\">Peak: {:.2}</text>\
         <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\" fill=\"#3498db\"/>\
         <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11.5\" fill=\"#2c3e50\">Trough: {:.2}</text>",
        leg_x + 10.0,
        leg_y + 16.0,
        leg_x + 30.0,
        leg_y + 16.0,
        leg_x + 38.0,
        leg_y + 20.0,
        prep.mean_ic,
        leg_x + 20.0,
        leg_y + 36.0,
        leg_x + 38.0,
        leg_y + 40.0,
        prep.cum_ic[prep.peak_idx],
        leg_x + 20.0,
        leg_y + 54.0,
        leg_x + 38.0,
        leg_y + 58.0,
        prep.cum_ic[prep.trough_idx],
    );

    // Top-right (or bottom-right when curve finishes in upper half) warm amber
    // Statistical Metrics card — auto-avoids overlapping the curve & Peak dot.
    let box_w = 198.0;
    let box_h = 80.0;
    let box_x = top_rect.x + top_rect.w - box_w - 10.0;
    let tail_start = prep.cum_ic.len().saturating_mul(3) / 4;
    let tail_mean = prep.cum_ic[tail_start..].iter().sum::<f64>()
        / ((prep.cum_ic.len() - tail_start).max(1) as f64);
    let y_mid = 0.5 * (top_y_min + top_y_max);
    let box_y = if tail_mean > y_mid {
        top_rect.y + top_rect.h - box_h - 10.0
    } else {
        top_rect.y + 8.0
    };
    let _ = write!(
        s,
        "<rect x=\"{box_x:.1}\" y=\"{box_y:.1}\" width=\"{box_w:.1}\" height=\"{box_h:.1}\" rx=\"5\" fill=\"#f5dfad\" fill-opacity=\"0.78\" stroke=\"#dfc284\"/>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11.5\" font-weight=\"600\" fill=\"#3b3120\">Statistical Metrics:</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11.2\" fill=\"#3b3120\">Mean RankIC: {:.4}</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11.2\" fill=\"#3b3120\">Ann ICIR: {:.2}</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11.2\" fill=\"#3b3120\">IC&gt;0 Ratio: {:.1}%</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11.2\" fill=\"#3b3120\">Observation Periods: {}</text>",
        box_x + box_w - 10.0,
        box_y + 16.0,
        box_x + box_w - 10.0,
        box_y + 31.0,
        prep.mean_ic,
        box_x + box_w - 10.0,
        box_y + 46.0,
        prep.ann_icir,
        box_x + box_w - 10.0,
        box_y + 61.0,
        prep.pos_ratio * 100.0,
        box_x + box_w - 10.0,
        box_y + 75.0,
        prep.daily_ic.len(),
    );

    // Top Y-axis label
    let _ = write!(
        s,
        "<text x=\"19\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12.5\" font-weight=\"700\" fill=\"#2c3e50\" transform=\"rotate(-90 19 {:.1})\">Cumulative RankIC</text>",
        top_rect.y + top_rect.h * 0.5,
        top_rect.y + top_rect.h * 0.5,
    );

    // -----------------------------------------------------------------------
    // 2. MIDDLE PANEL: Daily IC Bar Chart
    // -----------------------------------------------------------------------
    let mut ic_min = 0.0_f64;
    let mut ic_max = 0.0_f64;
    for &v in &prep.daily_ic {
        if v < ic_min {
            ic_min = v;
        }
        if v > ic_max {
            ic_max = v;
        }
    }
    let ic_span = (ic_max - ic_min).max(1e-4);
    let (mid_y_min, mid_y_max, mid_y_ticks, mid_y_dec) =
        nice_ticks(ic_min - ic_span * 0.06, ic_max + ic_span * 0.06, 5);

    let _ = write!(
        s,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#ffffff\" stroke=\"#d5dbe3\" stroke-width=\"1\"/>",
        mid_rect.x, mid_rect.y, mid_rect.w, mid_rect.h
    );
    for &yv in &mid_y_ticks {
        let py = map_y(yv, mid_y_min, mid_y_max, mid_rect);
        if py >= mid_rect.y - 0.5 && py <= mid_rect.y + mid_rect.h + 0.5 {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
                mid_rect.x,
                py,
                mid_rect.x + mid_rect.w,
                py
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11\" fill=\"#4a5568\">{:.*}</text>",
                mid_rect.x - 8.0,
                py + 3.8,
                mid_y_dec,
                yv
            );
        }
    }
    for (day, label) in &x_ticks {
        let px = map_x(*day, prep.x_min_day, prep.x_max_day, mid_rect);
        if px >= mid_rect.x && px <= mid_rect.x + mid_rect.w {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
                px,
                mid_rect.y,
                px,
                mid_rect.y + mid_rect.h
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11\" fill=\"#4a5568\" transform=\"rotate(-35 {:.1} {:.1})\">{}</text>",
                px + 4.0,
                mid_rect.y + mid_rect.h + 15.0,
                px + 4.0,
                mid_rect.y + mid_rect.h + 15.0,
                xml_escape(label)
            );
        }
    }

    // Daily IC vertical bars (batched into 2 SVG paths: positive slate-blue, negative coral)
    let mid_y0 = map_y(0.0, mid_y_min, mid_y_max, mid_rect);
    let bar_w = (mid_rect.w / (prep.daily_ic.len() as f64) * 0.72).clamp(0.75, 4.5);
    let mut pos_path = String::with_capacity(prep.daily_ic.len() * 14);
    let mut neg_path = String::with_capacity(prep.daily_ic.len() * 14);
    for (&day, &ic) in prep.ic_days.iter().zip(&prep.daily_ic) {
        let px = map_x(day as f64, prep.x_min_day, prep.x_max_day, mid_rect);
        let py = map_y(ic, mid_y_min, mid_y_max, mid_rect);
        if ic >= 0.0 {
            let _ = write!(pos_path, "M{px:.2},{mid_y0:.2}L{px:.2},{py:.2}");
        } else {
            let _ = write!(neg_path, "M{px:.2},{mid_y0:.2}L{px:.2},{py:.2}");
        }
    }
    if !pos_path.is_empty() {
        let _ = write!(
            s,
            "<path d=\"{pos_path}\" fill=\"none\" stroke=\"#6c8ebf\" stroke-opacity=\"0.48\" stroke-width=\"{bar_w:.2}\" clip-path=\"url(#{pfx}-clip-mid)\"/>"
        );
    }
    if !neg_path.is_empty() {
        let _ = write!(
            s,
            "<path d=\"{neg_path}\" fill=\"none\" stroke=\"#e07a5f\" stroke-opacity=\"0.55\" stroke-width=\"{bar_w:.2}\" clip-path=\"url(#{pfx}-clip-mid)\"/>"
        );
    }
    // Zero line over bars
    let _ = write!(
        s,
        "<line x1=\"{:.1}\" y1=\"{mid_y0:.1}\" x2=\"{:.1}\" y2=\"{mid_y0:.1}\" stroke=\"#9aa5b1\" stroke-width=\"1.0\" stroke-dasharray=\"4,3\"/>",
        mid_rect.x,
        mid_rect.x + mid_rect.w
    );
    if let Some(oos_d) = prep.oos_day {
        let ox = map_x(oos_d, prep.x_min_day, prep.x_max_day, mid_rect);
        let _ = write!(
            s,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#7f8c8d\" stroke-width=\"1.2\" stroke-dasharray=\"5,4\"/>",
            ox,
            mid_rect.y,
            ox,
            mid_rect.y + mid_rect.h
        );
    }

    // Middle Y-axis label + Date + italic footer stats strip
    let _ = write!(
        s,
        "<text x=\"19\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12.5\" font-weight=\"700\" fill=\"#2c3e50\" transform=\"rotate(-90 19 {:.1})\">Daily IC</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"700\" fill=\"#2c3e50\">Date</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" font-style=\"italic\" fill=\"#7f8c8d\">Mean RankIC: {:.4} | IC Std Dev: {:.4} | Ann ICIR: {:.2} | IC&gt;0 Ratio: {:.1}% | Source: {} ({}d)</text>",
        mid_rect.y + mid_rect.h * 0.5,
        mid_rect.y + mid_rect.h * 0.5,
        mid_rect.x + mid_rect.w * 0.5,
        mid_rect.y + mid_rect.h + 36.0,
        14.0,
        mid_rect.y + mid_rect.h + 44.0,
        prep.mean_ic,
        prep.std_ic,
        prep.ann_icir,
        prep.pos_ratio * 100.0,
        xml_escape(&opts.ic_source.to_uppercase()),
        prep.horizon,
    );

    // -----------------------------------------------------------------------
    // 3. BOTTOM PANEL: Grouped Cum Net Value
    // -----------------------------------------------------------------------
    let bot_title = if prep.inverted {
        "Grouped Cum Net Value (Inverted)"
    } else {
        "Grouped Cum Net Value"
    };
    let _ = write!(
        s,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"15.5\" font-weight=\"500\" fill=\"#2c3e50\">{bot_title}</text>",
        bot_rect.x + bot_rect.w * 0.5,
        bot_rect.y - 16.0,
    );

    let mut nav_min = f64::INFINITY;
    let mut nav_max = f64::NEG_INFINITY;
    for (_, curve) in &prep.deciles {
        for &v in curve {
            if v.is_finite() {
                if v < nav_min {
                    nav_min = v;
                }
                if v > nav_max {
                    nav_max = v;
                }
            }
        }
    }
    if !nav_min.is_finite() || !nav_max.is_finite() {
        nav_min = 0.0;
        nav_max = 2.0;
    }
    let nav_span = (nav_max - nav_min).max(0.1);
    let (bot_y_min, bot_y_max, bot_y_ticks, bot_y_dec) = nice_ticks(
        (nav_min - nav_span * 0.05).max(0.0_f64.min(nav_min)),
        nav_max + nav_span * 0.05,
        6,
    );

    let _ = write!(
        s,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#ffffff\" stroke=\"#d5dbe3\" stroke-width=\"1\"/>",
        bot_rect.x, bot_rect.y, bot_rect.w, bot_rect.h
    );
    for &yv in &bot_y_ticks {
        let py = map_y(yv, bot_y_min, bot_y_max, bot_rect);
        if py >= bot_rect.y - 0.5 && py <= bot_rect.y + bot_rect.h + 0.5 {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\"/>",
                bot_rect.x,
                py,
                bot_rect.x + bot_rect.w,
                py
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"11\" fill=\"#4a5568\">{:.*}</text>",
                bot_rect.x - 8.0,
                py + 3.8,
                bot_y_dec,
                yv
            );
        }
    }
    for (day, label) in &x_ticks {
        let px = map_x(*day, prep.x_min_day, prep.x_max_day, bot_rect);
        if px >= bot_rect.x && px <= bot_rect.x + bot_rect.w {
            let _ = write!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#eef1f5\" stroke-width=\"1\"/>",
                px,
                bot_rect.y,
                px,
                bot_rect.y + bot_rect.h
            );
            let _ = write!(
                s,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\" fill=\"#4a5568\">{}</text>",
                px,
                bot_rect.y + bot_rect.h + 18.0,
                xml_escape(label)
            );
        }
    }

    if let Some(oos_d) = prep.oos_day {
        let ox = map_x(oos_d, prep.x_min_day, prep.x_max_day, bot_rect);
        let _ = write!(
            s,
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#7f8c8d\" stroke-width=\"1.2\" stroke-dasharray=\"5,4\"/>",
            ox,
            bot_rect.y,
            ox,
            bot_rect.y + bot_rect.h
        );
    }

    let n_groups = prep.deciles.len();
    for (g_idx, (_label, curve)) in prep.deciles.iter().enumerate() {
        let color = decile_color(g_idx, n_groups);
        let mut d = String::with_capacity(curve.len() * 14);
        let mut started = false;
        for (&day, &val) in prep.nav_days.iter().zip(curve) {
            if !val.is_finite() {
                started = false;
                continue;
            }
            let px = map_x(day as f64, prep.x_min_day, prep.x_max_day, bot_rect);
            let py = map_y(val, bot_y_min, bot_y_max, bot_rect);
            let cmd = if !started {
                started = true;
                'M'
            } else {
                'L'
            };
            let _ = write!(d, "{cmd}{px:.2},{py:.2}");
        }
        let _ = write!(
            s,
            "<path class=\"{pfx}-decile-line\" data-decile=\"{g_idx}\" d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.7\" stroke-linejoin=\"round\" clip-path=\"url(#{pfx}-clip-bot)\"/>"
        );
    }

    // Outer right legend box
    let rl_x = bot_rect.x + bot_rect.w + 16.0;
    let rl_y = bot_rect.y;
    let row_h = (19.0_f64)
        .min((bot_rect.h - 16.0) / (n_groups.max(1) as f64))
        .max(12.0);
    let rl_h = (n_groups as f64) * row_h + 14.0;
    let _ = write!(
        s,
        "<rect x=\"{rl_x:.1}\" y=\"{rl_y:.1}\" width=\"{legend_w:.1}\" height=\"{rl_h:.1}\" rx=\"4\" fill=\"#ffffff\" stroke=\"#d5dbe3\"/>"
    );
    for (g_idx, (label, _)) in prep.deciles.iter().enumerate() {
        let color = decile_color(g_idx, n_groups);
        let cy = rl_y + 13.0 + (g_idx as f64) * row_h;
        let _ = write!(
            s,
            "<g class=\"{pfx}-legend-row\" data-decile=\"{g_idx}\" style=\"cursor:pointer;\">\
             <line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"{color}\" stroke-width=\"2.4\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"#2c3e50\">{}</text>\
             </g>",
            rl_x + 10.0,
            rl_x + 30.0,
            rl_x + 38.0,
            cy + 3.8,
            xml_escape(label)
        );
    }

    // Bottom Y-axis & X-axis labels
    let _ = write!(
        s,
        "<text x=\"19\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12.5\" fill=\"#2c3e50\" transform=\"rotate(-90 19 {:.1})\">Cumulative Net Value</text>\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"12\" fill=\"#2c3e50\">Date</text>",
        bot_rect.y + bot_rect.h * 0.5,
        bot_rect.y + bot_rect.h * 0.5,
        bot_rect.x + bot_rect.w * 0.5,
        bot_rect.y + bot_rect.h + 40.0,
    );

    // Interactive crosshair placeholder lines (hidden in static SVG, activated by HTML JS)
    if id_prefix.is_some() {
        let _ = write!(
            s,
            "<g id=\"{pfx}-xhair\" style=\"display:none;pointer-events:none;\">\
             <line id=\"{pfx}-xh-top\" x1=\"0\" y1=\"{:.1}\" x2=\"0\" y2=\"{:.1}\" stroke=\"#64748b\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>\
             <line id=\"{pfx}-xh-mid\" x1=\"0\" y1=\"{:.1}\" x2=\"0\" y2=\"{:.1}\" stroke=\"#64748b\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>\
             <line id=\"{pfx}-xh-bot\" x1=\"0\" y1=\"{:.1}\" x2=\"0\" y2=\"{:.1}\" stroke=\"#64748b\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>\
             </g>",
            top_rect.y,
            top_rect.y + top_rect.h,
            mid_rect.y,
            mid_rect.y + mid_rect.h,
            bot_rect.y,
            bot_rect.y + bot_rect.h,
        );
    }

    s.push_str("</svg>");
    (s, top_rect, mid_rect, bot_rect)
}

/// Render a standalone, crisp vector SVG tearsheet string.
pub fn render_quantile_tearsheet_svg(
    data: &TearsheetData,
    opts: &TearsheetOptions,
) -> Result<String, LabError> {
    let prep = prepare_series(data, opts)?;
    let (svg, _, _, _) = render_svg_inner(&prep, opts, None);
    Ok(svg)
}

/// Render a self-contained offline interactive HTML widget wrapping the Rust SVG
/// with synchronized 3-panel hover crosshair, live numeric tooltip, legend click
/// curve isolation, and one-click SVG download (zero external CDN requests).
pub fn render_quantile_tearsheet_html(
    data: &TearsheetData,
    opts: &TearsheetOptions,
) -> Result<String, LabError> {
    let prep = prepare_series(data, opts)?;
    // Deterministic short DOM prefix from payload statistics (safe for multiple cells in Jupyter).
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in prep.ic_dates[0].as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= prep.mean_ic.to_bits();
    hash ^= (prep.daily_ic.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let pfx = format!("afts_{:08x}", (hash ^ (hash >> 32)) as u32);

    let (svg, top_rect, mid_rect, bot_rect) = render_svg_inner(&prep, opts, Some(&pfx));
    let width = f64::from(opts.width.max(640));
    let height = f64::from(opts.height.max(540));

    // Compact JSON data payload for hover tooltip
    let mut payload = String::with_capacity(32 * 1024);
    payload.push('{');
    let _ = write!(
        payload,
        "\"w\":{width:.1},\"h\":{height:.1},\"xMin\":{:.2},\"xMax\":{:.2},\
         \"top\":[{:.1},{:.1},{:.1},{:.1}],\"mid\":[{:.1},{:.1},{:.1},{:.1}],\"bot\":[{:.1},{:.1},{:.1},{:.1}],",
        prep.x_min_day,
        prep.x_max_day,
        top_rect.x,
        top_rect.y,
        top_rect.w,
        top_rect.h,
        mid_rect.x,
        mid_rect.y,
        mid_rect.w,
        mid_rect.h,
        bot_rect.x,
        bot_rect.y,
        bot_rect.w,
        bot_rect.h,
    );
    payload.push_str("\"icDays\":[");
    for (i, d) in prep.ic_days.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let _ = write!(payload, "{d}");
    }
    payload.push_str("],\"icDates\":[");
    for (i, d) in prep.ic_dates.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        payload.push_str(&json_escape_str(d));
    }
    payload.push_str("],\"dailyIc\":[");
    for (i, v) in prep.daily_ic.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let _ = write!(payload, "{v:.5}");
    }
    payload.push_str("],\"cumIc\":[");
    for (i, v) in prep.cum_ic.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let _ = write!(payload, "{v:.4}");
    }
    payload.push_str("],\"navDays\":[");
    for (i, d) in prep.nav_days.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let _ = write!(payload, "{d}");
    }
    payload.push_str("],\"navDates\":[");
    for (i, d) in prep.nav_dates.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        payload.push_str(&json_escape_str(d));
    }
    payload.push_str("],\"deciles\":[");
    let n_g = prep.deciles.len();
    for (g_idx, (label, curve)) in prep.deciles.iter().enumerate() {
        if g_idx > 0 {
            payload.push(',');
        }
        let color = decile_color(g_idx, n_g);
        let _ = write!(
            payload,
            "{{\"name\":{},\"color\":{},\"v\":[",
            json_escape_str(label),
            json_escape_str(&color)
        );
        for (i, v) in curve.iter().enumerate() {
            if i > 0 {
                payload.push(',');
            }
            if v.is_finite() {
                let _ = write!(payload, "{v:.4}");
            } else {
                payload.push_str("null");
            }
        }
        payload.push_str("]}");
    }
    payload.push_str("]}");

    let html = format!(
        r#"<div id="{pfx}" style="position:relative;display:inline-block;max-width:{w}px;width:100%;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;">
  <div style="position:absolute;top:6px;right:10px;z-index:5;display:flex;gap:6px;">
    <button id="{pfx}-dl" type="button" style="font-size:11px;padding:3px 8px;border:1px solid #cbd5e1;border-radius:4px;background:#f8fafc;color:#334155;cursor:pointer;">Save SVG</button>
  </div>
  {svg}
  <div id="{pfx}-tip" style="display:none;position:absolute;z-index:10;pointer-events:none;background:rgba(15,23,42,0.92);color:#f8fafc;padding:8px 10px;border-radius:6px;font-size:11.5px;line-height:1.45;box-shadow:0 4px 14px rgba(0,0,0,0.22);min-width:175px;"></div>
  <script>(function(){{
    const D={payload};
    const root=document.getElementById("{pfx}");
    if(!root) return;
    const svg=document.getElementById("{pfx}-svg");
    const tip=document.getElementById("{pfx}-tip");
    const xh=document.getElementById("{pfx}-xhair");
    const xTop=document.getElementById("{pfx}-xh-top");
    const xMid=document.getElementById("{pfx}-xh-mid");
    const xBot=document.getElementById("{pfx}-xh-bot");
    function bsearch(arr,target){{
      let lo=0,hi=arr.length-1;
      while(lo<hi){{const m=(lo+hi)>>1;if(arr[m]<target)lo=m+1;else hi=m;}}
      if(lo>0 && Math.abs(arr[lo-1]-target)<Math.abs(arr[lo]-target)) return lo-1;
      return lo;
    }}
    let isolated=-1;
    const lines=root.querySelectorAll(".{pfx}-decile-line");
    const rows=root.querySelectorAll(".{pfx}-legend-row");
    function applyIso(){{
      lines.forEach(el=>{{
        const idx=Number(el.getAttribute("data-decile"));
        el.style.opacity=(isolated<0||isolated===idx)?"1":"0.15";
        el.style.strokeWidth=(isolated===idx)?"2.8":"1.7";
      }});
      rows.forEach(el=>{{
        const idx=Number(el.getAttribute("data-decile"));
        el.style.opacity=(isolated<0||isolated===idx)?"1":"0.35";
      }});
    }}
    rows.forEach(r=>r.addEventListener("click",()=>{{
      const idx=Number(r.getAttribute("data-decile"));
      isolated=(isolated===idx)?-1:idx;
      applyIso();
    }}));
    svg.addEventListener("dblclick",()=>{{isolated=-1;applyIso();}});
    svg.addEventListener("mousemove",(ev)=>{{
      const rect=svg.getBoundingClientRect();
      const sx=(ev.clientX-rect.left)*(D.w/rect.width);
      const sy=(ev.clientY-rect.top)*(D.h/rect.height);
      const inTop=(sx>=D.top[0]&&sx<=D.top[0]+D.top[2]&&sy>=D.top[1]&&sy<=D.top[1]+D.top[3]);
      const inMid=(sx>=D.mid[0]&&sx<=D.mid[0]+D.mid[2]&&sy>=D.mid[1]&&sy<=D.mid[1]+D.mid[3]);
      const inBot=(sx>=D.bot[0]&&sx<=D.bot[0]+D.bot[2]&&sy>=D.bot[1]&&sy<=D.bot[1]+D.bot[3]);
      if(!inTop&&!inMid&&!inBot){{xh.style.display="none";tip.style.display="none";return;}}
      const p=inBot?D.bot:D.top;
      const day=D.xMin+((sx-p[0])/p[2])*(D.xMax-D.xMin);
      const iIc=bsearch(D.icDays,day);
      const iNav=bsearch(D.navDays,day);
      const pxTop=D.top[0]+((D.icDays[iIc]-D.xMin)/(D.xMax-D.xMin))*D.top[2];
      const pxBot=D.bot[0]+((D.navDays[iNav]-D.xMin)/(D.xMax-D.xMin))*D.bot[2];
      xTop.setAttribute("x1",pxTop);xTop.setAttribute("x2",pxTop);
      xMid.setAttribute("x1",pxTop);xMid.setAttribute("x2",pxTop);
      xBot.setAttribute("x1",pxBot);xBot.setAttribute("x2",pxBot);
      xh.style.display="block";
      let html="<div style='font-weight:700;margin-bottom:4px;border-bottom:1px solid #334155;padding-bottom:3px;'>"+D.navDates[iNav]+"</div>";
      html+="<div>Cum IC ("+D.icDates[iIc]+"): <b>"+D.cumIc[iIc].toFixed(3)+"</b></div>";
      html+="<div>Daily IC: <b>"+(D.dailyIc[iIc]>=0?"+":"")+D.dailyIc[iIc].toFixed(4)+"</b></div>";
      if(D.deciles.length>0){{
        html+="<div style='margin-top:4px;border-top:1px solid #334155;padding-top:3px;'>";
        for(let g=D.deciles.length-1;g>=0;g--){{
          const dec=D.deciles[g];
          const v=dec.v[iNav];
          if(v===null||v===undefined) continue;
          const bold=(g===0||g===D.deciles.length-1)?"font-weight:700;":"";
          html+="<div style='display:flex;justify-content:space-between;gap:12px;"+bold+"'><span><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:"+dec.color+";margin-right:5px;'></span>"+dec.name+"</span><span>"+v.toFixed(3)+"</span></div>";
        }}
        html+="</div>";
      }}
      tip.innerHTML=html;
      tip.style.display="block";
      const left=(ev.clientX-rect.left)+16;
      const top=(ev.clientY-rect.top)+12;
      const maxL=rect.width-tip.offsetWidth-10;
      const maxT=rect.height-tip.offsetHeight-10;
      tip.style.left=Math.max(8,Math.min(left,maxL))+"px";
      tip.style.top=Math.max(8,Math.min(top,maxT))+"px";
    }});
    svg.addEventListener("mouseleave",()=>{{xh.style.display="none";tip.style.display="none";}});
    const dl=document.getElementById("{pfx}-dl");
    if(dl) dl.addEventListener("click",()=>{{
      const blob=new Blob([svg.outerHTML],{{type:"image/svg+xml;charset=utf-8"}});
      const a=document.createElement("a");
      a.href=URL.createObjectURL(blob);
      a.download="alfars_tearsheet.svg";
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    }});
  }})();</script>
</div>"#,
        w = width as u32,
    );
    Ok(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_data() -> TearsheetData {
        let dates: Vec<String> = (0..120)
            .map(|i| {
                let d =
                    NaiveDate::from_ymd_opt(2022, 1, 3).unwrap() + chrono::Duration::days(i * 3);
                d.format("%Y-%m-%d").to_string()
            })
            .collect();
        let daily_ic: Vec<f64> = (0..120)
            .map(|i| 0.04 + 0.06 * ((i as f64) * 0.23).sin())
            .collect();
        let mut deciles = Vec::new();
        for g in 0..10 {
            let drift = -0.002 + 0.0008 * (g as f64);
            let mut nav = Vec::with_capacity(120);
            let mut level = 1.0;
            for i in 0..120 {
                level *= 1.0 + drift + 0.003 * (((i + g) as f64) * 0.17).cos();
                nav.push(level);
            }
            deciles.push((format!("Q{}", g + 1), nav));
        }
        TearsheetData {
            horizon: 20,
            ic_dates: dates.clone(),
            daily_ic,
            nav_dates: dates,
            deciles,
        }
    }

    #[test]
    fn tearsheet_svg_and_html_render_cleanly_with_inversion_and_oos() {
        let data = sample_data();
        let opts = TearsheetOptions {
            title: None,
            ic_source: "vwap".into(),
            invert: false,
            oos_start: Some("2022-07-01".into()),
            width: 1200,
            height: 1060,
        };
        let svg = render_quantile_tearsheet_svg(&data, &opts).unwrap();
        assert!(svg.starts_with("<svg "));
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("Factor Cumulative 20-days RankIC"));
        assert!(svg.contains("Statistical Metrics:"));
        assert!(svg.contains("Observation Periods: 120"));
        assert!(svg.contains("Grouped Cum Net Value"));
        assert!(svg.contains("Decile 10"));
        assert!(svg.contains(">OOS<"));
        assert!(!svg.contains("NaN"));

        // Inverted mode flips Mean RankIC sign and marks title
        let mut inv_opts = opts.clone();
        inv_opts.invert = true;
        let inv_svg = render_quantile_tearsheet_svg(&data, &inv_opts).unwrap();
        assert!(inv_svg.contains("(Inverted)"));
        assert!(inv_svg.contains("Mean RankIC: -"));

        // Offline interactive HTML includes crosshair script and zero external URLs
        let html = render_quantile_tearsheet_html(&data, &opts).unwrap();
        assert!(html.contains("<svg "));
        assert!(html.contains("<script>"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("http://cdn"));
    }

    #[test]
    fn backtest_comparison_svg_and_html_render_cleanly() {
        let dates: Vec<String> = (0..60)
            .map(|i| {
                let d =
                    NaiveDate::from_ymd_opt(2024, 1, 2).unwrap() + chrono::Duration::days(i * 2);
                d.format("%Y-%m-%d").to_string()
            })
            .collect();
        let nav1: Vec<f64> = (0..60)
            .map(|i| 1.0 + 0.004 * (i as f64) + 0.02 * ((i as f64) * 0.25).sin())
            .collect();
        let nav2: Vec<f64> = (0..60)
            .map(|i| 1.0 + 0.002 * (i as f64) - 0.015 * ((i as f64) * 0.19).cos())
            .collect();
        let curves = vec![
            BacktestCurve {
                name: "Strategy A".into(),
                dates: dates.clone(),
                nav: nav1,
                sharpe: Some(1.85),
                ann_return: Some(0.18),
                max_drawdown: Some(-0.04),
                is_benchmark: false,
            },
            BacktestCurve {
                name: "Benchmark".into(),
                dates,
                nav: nav2,
                sharpe: Some(0.95),
                ann_return: Some(0.09),
                max_drawdown: Some(-0.06),
                is_benchmark: true,
            },
        ];
        let opts = BacktestComparisonOptions {
            title: Some("Unit Comparison".into()),
            width: 1200,
            height: 760,
        };
        let svg = render_backtest_comparison_svg(&curves, &opts).unwrap();
        assert!(svg.starts_with("<svg "));
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("Unit Comparison"));
        assert!(svg.contains("Strategy A"));
        assert!(svg.contains("Benchmark"));
        assert!(svg.contains("Underwater Drawdown"));
        assert!(!svg.contains("NaN"));

        let html = render_backtest_comparison_html(&curves, &opts).unwrap();
        assert!(html.contains("<svg "));
        assert!(html.contains("<script>"));
        assert!(!html.contains("https://"));
    }
}

/// One strategy or benchmark NAV curve for multi-curve portfolio comparison plotting.
#[derive(Debug, Clone)]
pub struct BacktestCurve {
    pub name: String,
    pub dates: Vec<String>,
    pub nav: Vec<f64>,
    pub sharpe: Option<f64>,
    pub ann_return: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub is_benchmark: bool,
}

/// Rendering parameters for `render_backtest_comparison_*`.
#[derive(Debug, Clone)]
pub struct BacktestComparisonOptions {
    pub title: Option<String>,
    pub width: u32,
    pub height: u32,
}

impl Default for BacktestComparisonOptions {
    fn default() -> Self {
        Self {
            title: None,
            width: 1200,
            height: 760,
        }
    }
}

fn comparison_palette(idx: usize) -> &'static str {
    const COLORS: [&str; 10] = [
        "#1f77b4", // steel blue
        "#d62728", // crimson
        "#2ca02c", // emerald
        "#9467bd", // violet
        "#ff7f0e", // tangerine
        "#17becf", // cyan
        "#e377c2", // rose
        "#8c564b", // sienna
        "#bcbd22", // olive
        "#0f766e", // deep teal
    ];
    COLORS[idx % COLORS.len()]
}

struct PreparedCurve {
    name: String,
    dates: Vec<String>,
    days: Vec<i64>,
    nav: Vec<f64>,
    drawdown: Vec<f64>,
    color: String,
    is_benchmark: bool,
    total_return: f64,
    sharpe: Option<f64>,
    max_drawdown: f64,
}

fn prepare_comparison_curves(curves: &[BacktestCurve]) -> Result<Vec<PreparedCurve>, LabError> {
    if curves.is_empty() {
        return Err(LabError::Internal(
            "backtest comparison plot requires at least 1 curve".into(),
        ));
    }
    let mut out = Vec::with_capacity(curves.len());
    let mut strat_color_idx = 0usize;
    for c in curves {
        if c.dates.is_empty() || c.dates.len() != c.nav.len() {
            return Err(LabError::Internal(format!(
                "backtest curve {:?} has empty or mismatched dates/nav lengths ({} vs {})",
                c.name,
                c.dates.len(),
                c.nav.len()
            )));
        }
        let mut days = Vec::with_capacity(c.dates.len());
        for d in &c.dates {
            days.push(parse_ymd_days(d)?);
        }
        let base = c
            .nav
            .iter()
            .copied()
            .find(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let mut norm_nav = Vec::with_capacity(c.nav.len());
        let mut dd = Vec::with_capacity(c.nav.len());
        let mut peak = 1.0_f64;
        let mut min_dd = 0.0_f64;
        for &raw in &c.nav {
            let v = if raw.is_finite() && raw > 0.0 {
                raw / base
            } else {
                *norm_nav.last().unwrap_or(&1.0)
            };
            if v > peak {
                peak = v;
            }
            let cur_dd = if peak > 0.0 { v / peak - 1.0 } else { 0.0 };
            if cur_dd < min_dd {
                min_dd = cur_dd;
            }
            norm_nav.push(v);
            dd.push(cur_dd);
        }
        let total_return = norm_nav.last().copied().unwrap_or(1.0) - 1.0;
        let color = if c.is_benchmark {
            "#475569".to_string()
        } else {
            let col = comparison_palette(strat_color_idx).to_string();
            strat_color_idx += 1;
            col
        };
        out.push(PreparedCurve {
            name: c.name.clone(),
            dates: c.dates.clone(),
            days,
            nav: norm_nav,
            drawdown: dd,
            color,
            is_benchmark: c.is_benchmark,
            total_return,
            sharpe: c.sharpe.filter(|v| v.is_finite()),
            max_drawdown: c.max_drawdown.filter(|v| v.is_finite()).unwrap_or(min_dd),
        });
    }
    Ok(out)
}

fn render_comparison_svg_inner(
    prepared: &[PreparedCurve],
    opts: &BacktestComparisonOptions,
    id_prefix: Option<&str>,
) -> (String, PanelRect, PanelRect, f64, f64) {
    let w = (opts.width.max(720)) as f64;
    let h = (opts.height.max(480)) as f64;
    let left_pad = 78.0;
    let right_legend_w = 240.0;
    let right_pad = 22.0;
    let plot_w = (w - left_pad - right_legend_w - right_pad).max(320.0);

    let top_y = 54.0;
    let gap = 52.0;
    let bottom_pad = 46.0;
    let avail_h = (h - top_y - gap - bottom_pad).max(240.0);
    let nav_h = (avail_h * 0.64).round();
    let dd_h = (avail_h - nav_h).max(100.0);

    let nav_rect = PanelRect {
        x: left_pad,
        y: top_y,
        w: plot_w,
        h: nav_h,
    };
    let dd_rect = PanelRect {
        x: left_pad,
        y: top_y + nav_h + gap,
        w: plot_w,
        h: dd_h,
    };

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut nav_min = 1.0_f64;
    let mut nav_max = 1.0_f64;
    let mut dd_min = -0.02_f64;
    for c in prepared {
        for &d in &c.days {
            let df = d as f64;
            if df < x_min {
                x_min = df;
            }
            if df > x_max {
                x_max = df;
            }
        }
        for &v in &c.nav {
            if v < nav_min {
                nav_min = v;
            }
            if v > nav_max {
                nav_max = v;
            }
        }
        for &v in &c.drawdown {
            if v < dd_min {
                dd_min = v;
            }
        }
    }
    if (x_max - x_min).abs() < 1.0 {
        x_max = x_min + 1.0;
    }
    let nav_pad = ((nav_max - nav_min).max(0.02)) * 0.08;
    let (ny0, ny1, n_ticks, n_dec) = nice_ticks(nav_min - nav_pad, nav_max + nav_pad, 6);
    let (dy0, _dy1, d_ticks, _) = nice_ticks((dd_min * 100.0) * 1.12, 0.0, 4);
    let dy1 = 0.0_f64;

    let x_map = |day: f64, r: PanelRect| -> f64 { r.x + ((day - x_min) / (x_max - x_min)) * r.w };
    let y_map = |v: f64, lo: f64, hi: f64, r: PanelRect| -> f64 {
        let span = (hi - lo).max(1e-12);
        r.y + r.h - ((v - lo) / span) * r.h
    };

    let mut svg = String::with_capacity(24 * 1024);
    let svg_id = id_prefix
        .map(|p| format!(r#" id="{p}-svg""#))
        .unwrap_or_default();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg"{svg_id} viewBox="0 0 {w:.0} {h:.0}" width="{w:.0}" height="{h:.0}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">"##,
    );

    let title_str = opts
        .title
        .as_deref()
        .unwrap_or("Portfolio Cumulative NAV & Drawdown Comparison");
    let _ = write!(
        svg,
        r##"<text x="{tx:.1}" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">{title}</text>"##,
        tx = nav_rect.x + nav_rect.w * 0.5,
        title = xml_escape(title_str),
    );

    let x_ticks = year_ticks(x_min, x_max);

    // Panel backgrounds & frames
    for r in [nav_rect, dd_rect] {
        let _ = write!(
            svg,
            r##"<rect x="{x:.1}" y="{y:.1}" width="{w:.1}" height="{h:.1}" fill="#fcfdff" stroke="#cbd5e1" stroke-width="1"/>"##,
            x = r.x,
            y = r.y,
            w = r.w,
            h = r.h,
        );
        for (day, _) in &x_ticks {
            let px = x_map(*day, r);
            if px > r.x + 1.0 && px < r.x + r.w - 1.0 {
                let _ = write!(
                    svg,
                    r##"<line x1="{px:.1}" y1="{y0:.1}" x2="{px:.1}" y2="{y1:.1}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>"##,
                    y0 = r.y,
                    y1 = r.y + r.h,
                );
            }
        }
    }

    // NAV grid & Y ticks
    for &t in &n_ticks {
        if t < ny0 - 1e-9 || t > ny1 + 1e-9 {
            continue;
        }
        let py = y_map(t, ny0, ny1, nav_rect);
        let _ = write!(
            svg,
            r##"<line x1="{x0:.1}" y1="{py:.1}" x2="{x1:.1}" y2="{py:.1}" stroke="#e2e8f0" stroke-width="1"/>"##,
            x0 = nav_rect.x,
            x1 = nav_rect.x + nav_rect.w,
        );
        let _ = write!(
            svg,
            r##"<text x="{tx:.1}" y="{ty:.1}" text-anchor="end" font-size="11" fill="#475569">{val:.prec$}</text>"##,
            tx = nav_rect.x - 8.0,
            ty = py + 4.0,
            val = t,
            prec = n_dec.max(2),
        );
    }
    // Baseline NAV = 1.0
    if ny0 < 1.0 && ny1 > 1.0 {
        let py1 = y_map(1.0, ny0, ny1, nav_rect);
        let _ = write!(
            svg,
            r##"<line x1="{x0:.1}" y1="{py1:.1}" x2="{x1:.1}" y2="{py1:.1}" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4,4"/>"##,
            x0 = nav_rect.x,
            x1 = nav_rect.x + nav_rect.w,
        );
    }
    let _ = write!(
        svg,
        r##"<text x="20" y="{cy:.1}" transform="rotate(-90 20 {cy:.1})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Cumulative NAV (Start = 1.0)</text>"##,
        cy = nav_rect.y + nav_rect.h * 0.5,
    );

    // Drawdown grid & Y ticks
    let _ = write!(
        svg,
        r##"<text x="{tx:.1}" y="{ty:.1}" font-size="12.5" font-weight="600" fill="#334155">Underwater Drawdown (%)</text>"##,
        tx = dd_rect.x,
        ty = dd_rect.y - 10.0,
    );
    for &t in &d_ticks {
        if t < dy0 - 1e-9 || t > dy1 + 1e-9 {
            continue;
        }
        let py = y_map(t, dy0, dy1, dd_rect);
        let _ = write!(
            svg,
            r##"<line x1="{x0:.1}" y1="{py:.1}" x2="{x1:.1}" y2="{py:.1}" stroke="#e2e8f0" stroke-width="1"/>"##,
            x0 = dd_rect.x,
            x1 = dd_rect.x + dd_rect.w,
        );
        let _ = write!(
            svg,
            r##"<text x="{tx:.1}" y="{ty:.1}" text-anchor="end" font-size="11" fill="#475569">{t:.1}%</text>"##,
            tx = dd_rect.x - 8.0,
            ty = py + 4.0,
        );
    }
    let _ = write!(
        svg,
        r##"<text x="20" y="{cy:.1}" transform="rotate(-90 20 {cy:.1})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Drawdown (%)</text>"##,
        cy = dd_rect.y + dd_rect.h * 0.5,
    );

    // X-axis tick labels under bottom panel
    for (day, label) in &x_ticks {
        let px = x_map(*day, dd_rect);
        let _ = write!(
            svg,
            r##"<text x="{px:.1}" y="{ty:.1}" text-anchor="middle" font-size="11" fill="#475569">{lbl}</text>"##,
            ty = dd_rect.y + dd_rect.h + 18.0,
            lbl = xml_escape(label),
        );
    }

    // Plot curves (NAV + Drawdown)
    for (idx, c) in prepared.iter().enumerate() {
        let mut nav_pts = String::with_capacity(c.days.len() * 14);
        let mut dd_pts = String::with_capacity(c.days.len() * 14);
        for i in 0..c.days.len() {
            let px = x_map(c.days[i] as f64, nav_rect);
            let py_n = y_map(c.nav[i], ny0, ny1, nav_rect);
            let py_d = y_map(c.drawdown[i] * 100.0, dy0, dy1, dd_rect);
            if i > 0 {
                nav_pts.push(' ');
                dd_pts.push(' ');
            }
            let _ = write!(nav_pts, "{px:.1},{py_n:.1}");
            let _ = write!(dd_pts, "{px:.1},{py_d:.1}");
        }
        let dash = if c.is_benchmark {
            r#" stroke-dasharray="6,4""#
        } else {
            ""
        };
        let sw = if c.is_benchmark { "1.8" } else { "2.1" };
        let cls = id_prefix
            .map(|p| format!(r#" class="{p}-curve" data-curve="{idx}""#))
            .unwrap_or_default();
        let _ = write!(
            svg,
            r##"<polyline{cls} fill="none" stroke="{col}" stroke-width="{sw}"{dash} points="{nav_pts}"/>"##,
            col = c.color,
        );
        if idx == 0
            && !c.is_benchmark
            && c.days.len() >= 2
            && let (Some(&first_day), Some(&last_day)) = (c.days.first(), c.days.last())
        {
            let x_first = x_map(first_day as f64, dd_rect);
            let x_last = x_map(last_day as f64, dd_rect);
            let y_zero = y_map(0.0, dy0, dy1, dd_rect);
            let _ = write!(
                svg,
                r##"<polygon fill="{col}" fill-opacity="0.10" points="{x_first:.1},{y_zero:.1} {dd_pts} {x_last:.1},{y_zero:.1}"/>"##,
                col = c.color,
            );
        }
        let _ = write!(
            svg,
            r##"<polyline{cls} fill="none" stroke="{col}" stroke-width="1.6"{dash} points="{dd_pts}"/>"##,
            col = c.color,
        );
    }

    // Outer-right legend card
    let leg_x = nav_rect.x + nav_rect.w + 16.0;
    let leg_y = nav_rect.y;
    let leg_w = right_legend_w - 16.0;
    let row_h = 34.0;
    let leg_h = (32.0 + (prepared.len() as f64) * row_h + 10.0).min(h - leg_y - 20.0);
    let _ = write!(
        svg,
        r##"<rect x="{leg_x:.1}" y="{leg_y:.1}" width="{leg_w:.1}" height="{leg_h:.1}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>"##,
    );
    let _ = write!(
        svg,
        r##"<text x="{tx:.1}" y="{ty:.1}" font-size="12" font-weight="700" fill="#0f172a">Strategies</text>"##,
        tx = leg_x + 12.0,
        ty = leg_y + 21.0,
    );
    for (idx, c) in prepared.iter().enumerate() {
        let ry = leg_y + 34.0 + (idx as f64) * row_h;
        if ry + 20.0 > leg_y + leg_h {
            break;
        }
        let dash = if c.is_benchmark {
            r#" stroke-dasharray="4,3""#
        } else {
            ""
        };
        let row_cls = id_prefix
            .map(|p| format!(r#" class="{p}-leg" data-curve="{idx}" style="cursor:pointer;""#))
            .unwrap_or_default();
        let mut label = c.name.clone();
        if label.chars().count() > 22 {
            label = label.chars().take(21).collect::<String>() + "…";
        }
        let kpi = match c.sharpe {
            Some(sr) => format!(
                "Ret {:+.1}% · SR {:.2} · DD {:.1}%",
                c.total_return * 100.0,
                sr,
                c.max_drawdown * 100.0
            ),
            None => format!(
                "Ret {:+.1}% · DD {:.1}%",
                c.total_return * 100.0,
                c.max_drawdown * 100.0
            ),
        };
        let _ = write!(
            svg,
            r##"<g{row_cls}><line x1="{lx1:.1}" y1="{ly:.1}" x2="{lx2:.1}" y2="{ly:.1}" stroke="{col}" stroke-width="2.4"{dash}/><text x="{tx:.1}" y="{ty1:.1}" font-size="11.5" font-weight="600" fill="#0f172a">{name}</text><text x="{tx:.1}" y="{ty2:.1}" font-size="10" fill="#64748b">{kpi}</text></g>"##,
            lx1 = leg_x + 12.0,
            lx2 = leg_x + 30.0,
            ly = ry + 6.0,
            col = c.color,
            tx = leg_x + 36.0,
            ty1 = ry + 10.0,
            ty2 = ry + 23.0,
            name = xml_escape(&label),
            kpi = xml_escape(&kpi),
        );
    }

    if let Some(p) = id_prefix {
        let _ = write!(
            svg,
            r##"<g id="{p}-xh" style="display:none;pointer-events:none;"><line id="{p}-xh-n" x1="0" y1="{ny0:.1}" x2="0" y2="{ny1:.1}" stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/><line id="{p}-xh-d" x1="0" y1="{dy0:.1}" x2="0" y2="{dy1:.1}" stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/></g>"##,
            ny0 = nav_rect.y,
            ny1 = nav_rect.y + nav_rect.h,
            dy0 = dd_rect.y,
            dy1 = dd_rect.y + dd_rect.h,
        );
    }

    svg.push_str("</svg>");
    (svg, nav_rect, dd_rect, x_min, x_max)
}

/// Render a standalone publication-grade multi-curve NAV + Drawdown SVG chart.
pub fn render_backtest_comparison_svg(
    curves: &[BacktestCurve],
    opts: &BacktestComparisonOptions,
) -> Result<String, LabError> {
    let prepared = prepare_comparison_curves(curves)?;
    let (svg, _, _, _, _) = render_comparison_svg_inner(&prepared, opts, None);
    Ok(svg)
}

/// Render an offline interactive HTML portfolio comparison tearsheet (zero external CDN).
pub fn render_backtest_comparison_html(
    curves: &[BacktestCurve],
    opts: &BacktestComparisonOptions,
) -> Result<String, LabError> {
    let prepared = prepare_comparison_curves(curves)?;
    let pfx = format!("alfars-btcmp-{}", prepared.len());
    let (svg, nav_rect, dd_rect, x_min, x_max) =
        render_comparison_svg_inner(&prepared, opts, Some(&pfx));
    let width = opts.width.max(720);
    let height = opts.height.max(480);

    let mut payload = String::with_capacity(16 * 1024);
    let _ = write!(
        payload,
        r#"{{"w":{width},"h":{height},"xMin":{x_min:.2},"xMax":{x_max:.2},"nav":[{nx:.1},{ny:.1},{nw:.1},{nh:.1}],"dd":[{dx:.1},{dy:.1},{dw:.1},{dh:.1}],"curves":["#,
        nx = nav_rect.x,
        ny = nav_rect.y,
        nw = nav_rect.w,
        nh = nav_rect.h,
        dx = dd_rect.x,
        dy = dd_rect.y,
        dw = dd_rect.w,
        dh = dd_rect.h,
    );
    for (i, c) in prepared.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let _ = write!(
            payload,
            r#"{{"name":{name},"color":{col},"days":["#,
            name = json_escape_str(&c.name),
            col = json_escape_str(&c.color),
        );
        for (j, &d) in c.days.iter().enumerate() {
            if j > 0 {
                payload.push(',');
            }
            let _ = write!(payload, "{d}");
        }
        payload.push_str(r#"],"dates":["#);
        for (j, ds) in c.dates.iter().enumerate() {
            if j > 0 {
                payload.push(',');
            }
            payload.push_str(&json_escape_str(ds));
        }
        payload.push_str(r#"],"nav":["#);
        for (j, &v) in c.nav.iter().enumerate() {
            if j > 0 {
                payload.push(',');
            }
            let _ = write!(payload, "{v:.5}");
        }
        payload.push_str(r#"],"dd":["#);
        for (j, &v) in c.drawdown.iter().enumerate() {
            if j > 0 {
                payload.push(',');
            }
            let _ = write!(payload, "{v:.5}");
        }
        payload.push_str("]}");
    }
    payload.push_str("]}");

    let html = format!(
        r##"<div id="{pfx}" style="position:relative;max-width:{width}px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:8px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin:0 4px 4px 4px;font-size:11.5px;color:#64748b;">
    <span>Hover to inspect NAV / Drawdown · Click legend to isolate · Double-click to reset</span>
    <button id="{pfx}-dl" type="button" style="border:1px solid #cbd5e1;background:#f8fafc;color:#334155;border-radius:4px;padding:2px 8px;font-size:11px;cursor:pointer;">Save SVG</button>
  </div>
  {svg}
  <div id="{pfx}-tip" style="display:none;position:absolute;z-index:10;pointer-events:none;background:rgba(15,23,42,0.92);color:#f8fafc;padding:8px 10px;border-radius:6px;font-size:11.5px;line-height:1.45;box-shadow:0 4px 14px rgba(0,0,0,0.22);min-width:190px;"></div>
  <script>(function(){{
    const D={payload};
    const root=document.getElementById("{pfx}");
    if(!root) return;
    const svg=document.getElementById("{pfx}-svg");
    const tip=document.getElementById("{pfx}-tip");
    const xh=document.getElementById("{pfx}-xh");
    const xN=document.getElementById("{pfx}-xh-n");
    const xD=document.getElementById("{pfx}-xh-d");
    function bsearch(arr,target){{
      let lo=0,hi=arr.length-1;
      while(lo<hi){{const m=(lo+hi)>>1;if(arr[m]<target)lo=m+1;else hi=m;}}
      if(lo>0 && Math.abs(arr[lo-1]-target)<Math.abs(arr[lo]-target)) return lo-1;
      return lo;
    }}
    let iso=-1;
    const lines=root.querySelectorAll(".{pfx}-curve");
    const rows=root.querySelectorAll(".{pfx}-leg");
    function applyIso(){{
      lines.forEach(el=>{{
        const idx=Number(el.getAttribute("data-curve"));
        el.style.opacity=(iso<0||iso===idx)?"1":"0.15";
      }});
      rows.forEach(el=>{{
        const idx=Number(el.getAttribute("data-curve"));
        el.style.opacity=(iso<0||iso===idx)?"1":"0.35";
      }});
    }}
    rows.forEach(r=>r.addEventListener("click",()=>{{
      const idx=Number(r.getAttribute("data-curve"));
      iso=(iso===idx)?-1:idx;
      applyIso();
    }}));
    svg.addEventListener("dblclick",()=>{{iso=-1;applyIso();}});
    svg.addEventListener("mousemove",(ev)=>{{
      const rect=svg.getBoundingClientRect();
      const sx=(ev.clientX-rect.left)*(D.w/rect.width);
      const sy=(ev.clientY-rect.top)*(D.h/rect.height);
      const inNav=(sx>=D.nav[0]&&sx<=D.nav[0]+D.nav[2]&&sy>=D.nav[1]&&sy<=D.nav[1]+D.nav[3]);
      const inDd=(sx>=D.dd[0]&&sx<=D.dd[0]+D.dd[2]&&sy>=D.dd[1]&&sy<=D.dd[1]+D.dd[3]);
      if(!inNav&&!inDd){{xh.style.display="none";tip.style.display="none";return;}}
      const day=D.xMin+((sx-D.nav[0])/D.nav[2])*(D.xMax-D.xMin);
      const refC=D.curves[0];
      const refIdx=bsearch(refC.days,day);
      const px=D.nav[0]+((refC.days[refIdx]-D.xMin)/(D.xMax-D.xMin))*D.nav[2];
      xN.setAttribute("x1",px);xN.setAttribute("x2",px);
      xD.setAttribute("x1",px);xD.setAttribute("x2",px);
      xh.style.display="block";
      let h="<div style='font-weight:700;margin-bottom:4px;border-bottom:1px solid #334155;padding-bottom:3px;'>"+refC.dates[refIdx]+"</div>";
      D.curves.forEach(c=>{{
        const i=bsearch(c.days,day);
        h+="<div style='display:flex;justify-content:space-between;gap:12px;'><span><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:"+c.color+";margin-right:5px;'></span>"+c.name+"</span><span>"+c.nav[i].toFixed(3)+" ("+(c.dd[i]*100).toFixed(1)+"%)</span></div>";
      }});
      tip.innerHTML=h;
      tip.style.display="block";
      const left=(ev.clientX-rect.left)+16;
      const top=(ev.clientY-rect.top)+12;
      tip.style.left=Math.max(8,Math.min(left,rect.width-tip.offsetWidth-10))+"px";
      tip.style.top=Math.max(8,Math.min(top,rect.height-tip.offsetHeight-10))+"px";
    }});
    svg.addEventListener("mouseleave",()=>{{xh.style.display="none";tip.style.display="none";}});
    const dl=document.getElementById("{pfx}-dl");
    if(dl) dl.addEventListener("click",()=>{{
      const blob=new Blob([svg.outerHTML],{{type:"image/svg+xml;charset=utf-8"}});
      const a=document.createElement("a");
      a.href=URL.createObjectURL(blob);
      a.download="alfars_backtest_comparison.svg";
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    }});
  }})();</script>
</div>"##
    );
    Ok(html)
}
