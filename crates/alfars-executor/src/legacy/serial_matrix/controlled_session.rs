//! CR-154: private, transactional continuation of the unchanged controlled T2 core.
use super::controlled_exchange::{
    ControlledExchangeRuntime, ControlledExchangeState, ControlledShareExchangeTrace,
};
use super::{
    ControlledMatrixTrace, ExecError, MatrixCostDecl, SerialMatrixOutput,
    ShareExchangeKernelInputs, TradableState, TradingDate,
};
use alfars_data::legacy::research::ShareExchangeSnapshot;

#[derive(Clone)]
pub(super) struct ControlledCarry {
    pub positions: Vec<f64>,
    pub equity: f64,
}

pub struct ControlledMatrixSession {
    asset_keys: Vec<u64>,
    calendar: Vec<TradingDate>,
    price_owner: String,
    cost: MatrixCostDecl,
    carry: ControlledCarry,
    last_close: Vec<f64>,
    last_row: Option<usize>,
    exchange: Option<ControlledExchangeState>,
    last_scales: Vec<f64>,
}

#[derive(Clone, Copy)]
pub struct ControlledChunkInput<'a> {
    pub dates: &'a [TradingDate],
    pub asset_keys: &'a [u64],
    pub price_owner: &'a str,
    pub close: &'a [f64],
    pub execution_price: &'a [f64],
    pub tradable_state: &'a [TradableState],
    pub share_exchange: Option<&'a ShareExchangeKernelInputs<'a>>,
}

#[derive(Clone, Copy)]
pub struct ControlledChunkBudget {
    pub available_bytes: usize,
    pub callback_workspace_bytes: usize,
}

pub struct ControlledMatrixChunk {
    pub first_original_row: usize,
    pub includes_initial_anchor: bool,
    pub output: SerialMatrixOutput,
    pub trace: ControlledMatrixTrace,
    pub share_exchange: Option<ControlledShareExchangeTrace>,
}

pub(super) type ControlledChunkDecision<'a> =
    dyn FnMut(usize, &[f64], usize) -> Result<Vec<f64>, ExecError> + 'a;

fn invalid(message: &str) -> ExecError {
    ExecError::OwnerMismatch(format!("controlled continuation: {message}"))
}

fn bytes(parts: &[(usize, usize)]) -> Result<usize, ExecError> {
    parts.iter().try_fold(0usize, |total, (count, size)| {
        count
            .checked_mul(*size)
            .and_then(|b| total.checked_add(b))
            .ok_or_else(|| ExecError::ResourceLimit("controlled allocation overflow".into()))
    })
}

impl ControlledMatrixSession {
    pub fn new(
        asset_keys: &[u64],
        calendar: &[TradingDate],
        price_owner: &str,
        cost: MatrixCostDecl,
        max_session_allocation_bytes: usize,
    ) -> Result<Self, ExecError> {
        if asset_keys.len() < 2
            || calendar.len() < 3
            || calendar.windows(2).any(|w| w[0] >= w[1])
            || asset_keys
                .iter()
                .enumerate()
                .any(|(i, key)| asset_keys[..i].contains(key))
            || price_owner.is_empty()
        {
            return Err(invalid("invalid immutable axes or price owner"));
        }
        if [
            cost.buy_fee,
            cost.sell_fee,
            cost.buy_slippage,
            cost.sell_slippage,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(ExecError::InvalidCost("invalid controlled cost".into()));
        }
        let required = bytes(&[
            (1, size_of::<Self>()),
            (asset_keys.len(), size_of::<u64>()),
            (calendar.len(), size_of::<TradingDate>()),
            (price_owner.len(), 1),
            (asset_keys.len(), 2 * size_of::<f64>()),
        ])?;
        if required > max_session_allocation_bytes {
            return Err(ExecError::ResourceLimit(format!(
                "controlled session needs {required} bytes"
            )));
        }
        Ok(Self {
            asset_keys: asset_keys.to_vec(),
            calendar: calendar.to_vec(),
            price_owner: price_owner.to_owned(),
            cost,
            carry: ControlledCarry {
                positions: vec![0.0; asset_keys.len()],
                equity: 0.0,
            },
            last_close: vec![0.0; asset_keys.len()],
            last_row: None,
            exchange: None,
            last_scales: Vec::new(),
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "quarantined controlled session constructor mirrors share-exchange axis and budget parameters"
    )]
    pub fn with_share_exchange(
        asset_keys: &[u64],
        calendar: &[TradingDate],
        price_owner: &str,
        symbols: &[String],
        source: &ShareExchangeSnapshot,
        cost: MatrixCostDecl,
        max_session_allocation_bytes: usize,
    ) -> Result<Self, ExecError> {
        if symbols.len() != asset_keys.len() {
            return Err(invalid("symbol/asset axes differ"));
        }
        let reserve = ControlledExchangeState::reservation(source, symbols, asset_keys.len())?;
        let extra = bytes(&[(1, reserve), (asset_keys.len(), size_of::<f64>())])?;
        let base_grant = max_session_allocation_bytes
            .checked_sub(extra)
            .ok_or_else(|| {
                ExecError::ResourceLimit("controlled event session exceeds grant".into())
            })?;
        let mut session = Self::new(asset_keys, calendar, price_owner, cost, base_grant)?;
        session.exchange = Some(ControlledExchangeState::new(
            source, symbols, calendar, reserve,
        )?);
        session.last_scales = vec![f64::NAN; asset_keys.len()];
        Ok(session)
    }

    pub fn last_completed_row(&self) -> Option<usize> {
        self.last_row
    }

    pub fn retained_allocation_bytes(&self) -> usize {
        size_of::<Self>()
            + self.asset_keys.capacity() * size_of::<u64>()
            + self.calendar.capacity() * size_of::<TradingDate>()
            + self.price_owner.capacity()
            + (self.carry.positions.capacity() + self.last_close.capacity()) * size_of::<f64>()
            + self.last_scales.capacity() * size_of::<f64>()
            + self
                .exchange
                .as_ref()
                .map_or(0, ControlledExchangeState::retained_bytes)
    }

    pub fn run_chunk(
        &mut self,
        input: ControlledChunkInput<'_>,
        budget: ControlledChunkBudget,
        decision: &mut ControlledChunkDecision<'_>,
    ) -> Result<ControlledMatrixChunk, ExecError> {
        let n = input.dates.len();
        let m = self.asset_keys.len();
        let start = self.last_row.unwrap_or(0);
        let end = start
            .checked_add(n)
            .ok_or_else(|| invalid("date overflow"))?;
        let cells = n
            .checked_mul(m)
            .ok_or_else(|| invalid("chunk shape overflow"))?;
        if !(2..=252).contains(&n)
            || end > self.calendar.len()
            || input.asset_keys != self.asset_keys
            || input.price_owner != self.price_owner
            || input.dates != &self.calendar[start..end]
            || input.close.len() != cells
            || input.execution_price.len() != cells
            || input.tradable_state.len() != cells
        {
            return Err(invalid("chunk axes, calendar or owner mismatch"));
        }
        if self.last_row.is_some()
            && input.close[..m]
                .iter()
                .zip(&self.last_close)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(invalid("overlap close changed price coordinate"));
        }
        let event_reserve = match (&self.exchange, input.share_exchange) {
            (Some(state), Some(events)) => {
                let reserve = state.chunk_reservation(events, n)?;
                state.validate_shape(events, input.dates)?;
                if self.last_row.is_some()
                    && events.share_scales[..m]
                        .iter()
                        .zip(&self.last_scales)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(invalid("overlap share scales changed"));
                }
                reserve
            }
            (None, None) => 0,
            _ => return Err(invalid("event inputs do not match constructor")),
        };
        // Live owners: session, staged carry, core prices/weights/sizing, full
        // trace/output, scalar scratch and returned target. Trace capacity is
        // reserved exactly, avoiding geometric growth. Callback state is disjoint.
        let required = bytes(&[
            (1, self.retained_allocation_bytes()),
            (cells, 9 * size_of::<f64>()),
            (n, 7 * size_of::<f64>()),
            (m, 6 * size_of::<f64>() + size_of::<bool>()),
            (
                1,
                size_of::<ControlledCarry>()
                    + size_of::<ControlledMatrixChunk>()
                    + 8 * size_of::<Vec<f64>>(),
            ),
            (1, budget.callback_workspace_bytes),
            (1, event_reserve),
        ])?;
        if required > budget.available_bytes {
            return Err(ExecError::ResourceLimit(format!(
                "controlled chunk needs {required} bytes; grant {}",
                budget.available_bytes
            )));
        }
        if let (Some(_state), Some(events)) = (&self.exchange, input.share_exchange) {
            ControlledExchangeState::validate_source(events)?;
        }
        let mut staged = self.carry.clone();
        let mut staged_exchange = self.exchange.clone();
        let mut event_runtime = staged_exchange
            .as_mut()
            .zip(input.share_exchange)
            .map(|(state, events)| ControlledExchangeRuntime::new(state, events, start));
        let mut callback = |row, weights: &[f64]| {
            let targets = decision(start + row, weights, budget.callback_workspace_bytes)?;
            if targets.capacity() > m {
                return Err(ExecError::ResourceLimit(
                    "controlled target capacity exceeds asset count".into(),
                ));
            }
            Ok(targets)
        };
        let (output, trace) = super::controlled_matrix_core(
            input.close,
            input.execution_price,
            input.tradable_state,
            n,
            m,
            &self.cost,
            &mut callback,
            Some(&mut staged),
            event_runtime.as_mut(),
        )?;
        let share_exchange = event_runtime.map(ControlledExchangeRuntime::finish);
        let includes_initial_anchor = self.last_row.is_none();
        self.carry = staged;
        self.exchange = staged_exchange;
        if let Some(events) = input.share_exchange {
            self.last_scales
                .copy_from_slice(&events.share_scales[(n - 1) * m..]);
        }
        self.last_close.copy_from_slice(&input.close[(n - 1) * m..]);
        self.last_row = Some(end - 1);
        Ok(ControlledMatrixChunk {
            first_original_row: start,
            includes_initial_anchor,
            output,
            trace,
            share_exchange,
        })
    }
}
