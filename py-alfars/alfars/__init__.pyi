"""Type stubs for `alfars` (declarative Python facade over native Rust `alfars._core`)."""

from collections.abc import Callable, ItemsView, Iterator, KeysView, Mapping, Sequence, ValuesView
from datetime import date, datetime
from os import PathLike
from typing import Any, Literal, Self, TypeAlias

import numpy as np
from numpy.typing import NDArray

__version__: str

class _UniverseHandle:
    @property
    def name(self) -> str: ...
    @property
    def base(self) -> str: ...
    @property
    def excludes(self) -> list[str]: ...
    @property
    def axis_fingerprint(self) -> str: ...
    def members(self, day: date | int | str) -> list[str]: ...

class UniverseNS:
    def define(
        self,
        name: str,
        *,
        base: str,
        exclude: list[str] | None = None,
        liquidity: str | None = None,
    ) -> _UniverseHandle: ...
    def from_field(
        self,
        name_or_field: str,
        mask_expr: str | None = None,
        *,
        set_default: bool = False,
    ) -> str: ...
    def register(
        self,
        *specs: UniverseSpec | Sequence[UniverseSpec],
        default: str | None = None,
    ) -> list[str]: ...
    def stats(
        self,
        name: str,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> dict[str, object]: ...
    def members(self, name: str, day: date | int | str) -> list[str]: ...
    @property
    def current(self) -> str | None: ...

class DataNS:
    def panel(
        self,
        codes: Sequence[str] | None = None,
        fields: str | Sequence[str] | None = None,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        cutoff: date | int | str | None = None,
        adjusted: bool = True,
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> dict[str, object]: ...
    def attach(
        self,
        source: str | PathLike[str] | object,
        *,
        on: Sequence[str] | None = None,
        fields: Sequence[str] | None = None,
        aliases: Mapping[str, str] | None = None,
    ) -> list[str]: ...
    def string_columns(self) -> list[str]: ...
    def string_panel(
        self,
        field: str,
        *,
        start: date | int | str | None = None,
        end: date | int | str | None = None,
    ) -> dict[str, object]: ...

class RemoteHttpBackend:
    """Declarative remote HTTP compute backend adapter built atop zero-PII DesensitizedBundle.

    URLs, tokens, and custom auth headers are never serialized into ``to_dict()``,
    ``to_json()``, ``repr()``, ``Pipeline.fingerprint``, or error messages.
    """
    def __init__(
        self,
        *,
        url: str | None = None,
        url_env: str = "ALFARS_ML_REMOTE_URL",
        token_env: str | None = "ALFARS_ML_REMOTE_TOKEN",
        auth_header: str = "Authorization",
        auth_scheme: str = "Bearer",
        headers: Mapping[str, str] | None = None,
        timeout_secs: float = 300.0,
        verify_tls: bool = True,
        allow_redirects: bool = False,
    ) -> None: ...
    @property
    def url_env(self) -> str: ...
    @property
    def token_env(self) -> str | None: ...
    @property
    def auth_header(self) -> str: ...
    @property
    def auth_scheme(self) -> str: ...
    @property
    def timeout_secs(self) -> float: ...
    @property
    def verify_tls(self) -> bool: ...
    @property
    def allow_redirects(self) -> bool: ...
    def to_dict(self) -> dict[str, object]: ...
    def to_json(self) -> str: ...

class MlNS:
    def export_bundle(
        self,
        factors: object,
        *,
        bundle_dir: str | PathLike[str],
        key_path: str | PathLike[str],
        label: str | None = None,
        mask: str | Factor | None = ...,
        purge_gap: int | None = None,
        transform: Literal["cs_rank", "cs_rank_gauss", "cs_zscore"] = "cs_rank_gauss",
        seed: int = 42,
    ) -> dict[str, object]: ...
    def import_predictions(
        self,
        predictions: object,
        *,
        bundle_id: str,
        key_path: str | PathLike[str],
        name: str = "external_ml_pred",
        already_lagged: bool = True,
    ) -> Factor: ...
    def submit_bundle(
        self,
        bundle_dir: str | PathLike[str],
        *,
        backend: RemoteHttpBackend,
        key_path: str | PathLike[str],
        bundle_id: str | None = None,
        name: str = "external_ml_pred",
        already_lagged: bool = True,
    ) -> Factor: ...
    def run_remote(
        self,
        factors: object,
        *,
        backend: RemoteHttpBackend,
        label: str | None = None,
        mask: str | Factor | None = ...,
        purge_gap: int | None = None,
        transform: Literal["cs_rank", "cs_rank_gauss", "cs_zscore"] = "cs_rank_gauss",
        seed: int = 42,
        name: str = "external_ml_pred",
        already_lagged: bool = True,
        bundle_dir: str | PathLike[str] | None = None,
        key_path: str | PathLike[str] | None = None,
    ) -> Factor: ...

class FactorNS:
    def eval(
        self,
        expression: str,
        *,
        direction: str = "long",
        universe: str | None = None,
        mask: str | None = ...,
        market: str = "CN",
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
    ) -> Factor: ...
    def eval_raw(
        self,
        expression: str,
        *,
        direction: str = "long",
        universe: str | None = None,
        mask: str | None = ...,
        market: str = "CN",
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> dict[str, object]: ...
    def eval_many(
        self,
        expressions: dict[str, str] | Sequence[tuple[str, str]],
        *,
        direction: str = "long",
        universe: str | None = None,
        mask: str | None = ...,
        market: str = "CN",
        on_result: object | None = None,
        batch_size: int | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        strict: bool = False,
    ) -> dict[str, object]: ...
    def eval_many_raw(
        self,
        expressions: dict[str, str] | Sequence[tuple[str, str]],
        *,
        direction: str = "long",
        universe: str | None = None,
        mask: str | None = ...,
        market: str = "CN",
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> dict[str, object]: ...
    def from_matrix(
        self,
        dates: Sequence[date | int | str],
        codes: Sequence[str],
        values: object,
        *,
        name: str = "custom",
        direction: str = "long",
        already_lagged: bool = False,
        market: str = "CN",
    ) -> Factor: ...
    def from_polars(
        self,
        df: object,
        *,
        value_col: str,
        date_col: str = "trade_date",
        code_col: str = "ts_code",
        name: str | None = None,
        direction: str = "long",
        already_lagged: bool = False,
        market: str = "CN",
    ) -> Factor: ...
    def postprocess(
        self,
        factor: Factor,
        *,
        winsorize: str | tuple[str, float] | tuple[str, float, float] | None = ...,
        industry: str | None = "sw_l1",
        size: str | None = "log_circ_mv",
        neutralize: Sequence[str | Factor] | None = None,
        mask: str | Factor | None = ...,
        weights: str = "ols",
        missing_industry: str = "drop",
        standardize: str | None = "zscore",
        cutoff: date | int | str | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
    ) -> Factor: ...
    def postprocess_many(
        self,
        factors: Mapping[str, Factor] | Sequence[tuple[str, Factor]],
        *,
        winsorize: str | tuple[str, float] | tuple[str, float, float] | None = ...,
        industry: str | None = "sw_l1",
        size: str | None = "log_circ_mv",
        neutralize: Sequence[str | Factor] | None = None,
        mask: str | Factor | None = ...,
        weights: str = "ols",
        missing_industry: str = "drop",
        standardize: str | None = "zscore",
        cutoff: date | int | str | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
    ) -> dict[str, Factor]: ...
    def corr_matrix(
        self,
        factors: Mapping[str, Factor] | Sequence[tuple[str, Factor]],
        *,
        mask: str | Factor | None = ...,
        method: str = "spearman",
        window: tuple[date | int | str, date | int | str] | None = None,
        min_obs: int = 10,
        min_days: int = 1,
        cutoff: date | int | str | None = None,
        max_threads: int | None = None,
    ) -> FactorCorrMatrix: ...
    def orth_ic_batch(
        self,
        factors: Mapping[str, Factor] | Sequence[tuple[str, Factor]],
        basis: Mapping[str, Factor] | Sequence[tuple[str, Factor]],
        *,
        mask: str | Factor | None = ...,
        horizons: Sequence[int] | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        cutoff: date | int | str | None = None,
        min_obs: int = 10,
        min_days: int = 5,
        hac_lags: int | None = None,
        include_intercept: bool = True,
        orthogonalize_returns: bool = False,
        price_field: str = "close",
        max_threads: int | None = None,
    ) -> BatchOrthIcReport: ...
    def profile(self) -> FactorWarehouseConfig: ...
    def reserve(self, candidate: FactorCandidate | Mapping[str, object]) -> FactorReservation: ...
    def test_batch(
        self,
        candidates: Sequence[FactorCandidate | Mapping[str, object]],
        *,
        fdr_alpha: float | None = None,
        reason: str | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        train_end: date | int | str | None = None,
        groups: int | None = None,
        ic_horizon: int | None = None,
        execution: str | None = None,
        mask: str | None = None,
        actor: str | None = None,
        family: str | None = None,
    ) -> DeclarativeFactorBatchReport: ...
    def revise_policy(
        self,
        family_id: str,
        *,
        fdr_method: str,
        fdr_alpha: float,
        minimum_effect: float,
        desired_power: float,
        actor: str,
        reason: str,
        max_task_allocation_bytes: int | None = None,
        min_monotonicity: float | None = None,
    ) -> DeclarativeFactorBatchReport: ...
    def get(self, release_id: str) -> DeclarativeFactorRecord: ...
    def history(
        self,
        release_id: str,
        after_event_id: str | None = None,
        limit: int = 100,
    ) -> DeclarativeFactorHistory: ...
    def aliases(
        self,
        release_id: str,
        after_candidate_id: str | None = None,
        limit: int = 100,
    ) -> list[FactorCandidate]: ...
    def list(
        self,
        status: Literal[
            "registered",
            "rejected",
            "invalidated",
            "retired",
            "sandbox",
            "candidate",
            "any",
        ]
        | None = "registered",
        freshness: Literal["valid", "due", "invalid", "any"] | None = None,
        family_id: str | None = None,
        tags: list[str] | None = None,
        after_release_id: str | None = None,
        limit: int = 100,
        *,
        role: Literal["alpha", "context"] | None = None,
        pillar: str | None = None,
        search: str | None = None,
    ) -> DeclarativeFactorPage: ...
    def export_catalog(
        self,
        *,
        format: Literal["markdown", "html"] = "markdown",
        role: Literal["alpha", "context"] | None = None,
        include_graveyard: bool = True,
        path: str | PathLike[str] | None = None,
    ) -> str: ...

class ClusterNS:
    """Single-authority distributed discovery control surface (``lab.cluster``)."""
    def profile(self) -> FactorResearchProfile:
        """Return the frozen ``FactorResearchProfile`` bound to the distributed research coordinator."""
    def snapshot(
        self,
        dataset: str,
        profile: FactorResearchProfile,
        limits: DistributedTaskLimits,
    ) -> tuple[str, str, list[int]]:
        """Materialize a content-addressed PIT mining snapshot for a dataset and research profile."""
    def start(self) -> str:
        """Start the distributed research coordinator HTTP listener and return its bound endpoint."""
    def stop(self) -> None:
        """Stop the distributed research coordinator HTTP listener and join its server thread."""
    def create(self, spec: MiningWaveSpec) -> MiningWave:
        """Register a new content-addressed distributed mining wave from ``spec``."""
    def wave(self, wave_id: str) -> MiningWave:
        """Fetch the current durable state snapshot for ``wave_id``."""
    def start_discovery(self, wave_id: str) -> MiningWave:
        """Transition a draft mining wave into active worker discovery."""
    def workers(self, *, maximum: int) -> list[ResearchWorkerSession]:
        """List up to ``maximum`` registered distributed research worker sessions."""
    def drain(self, worker_id: str) -> ResearchWorkerDrainReceipt:
        """Gracefully drain a registered worker and release its active leases."""
    def close_discovery(self, wave_id: str) -> MiningWave:
        """Close worker discovery for ``wave_id`` and freeze completed candidate records."""
    def admit(self, wave_id: str) -> dict[str, Any]:
        """Admit a closed discovery wave through factor-batch evaluation and warehouse governance."""

class AlfarsLab:
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type, exc_value, traceback) -> bool: ...
    @classmethod
    def from_env(cls, data_env: DataEnv | None = None) -> AlfarsLab: ...
    @classmethod
    def from_config(cls, path: str | PathLike[str]) -> AlfarsLab:
        """Construct an ``AlfarsLab`` from a fail-closed TOML startup config file.

        Supports ``tushare`` ``product`` values
        ``"stock" | "fund" | "cb" | "index" | "futures" | "option" | "macro" | "calendar"``
        and dataset ``frequency`` / route keys
        ``"1d" | "1q" | "1h" | "8h" | "5m" | "1m" | "tick"``.
        """
    @classmethod
    def from_parquet(
        cls,
        path: str | PathLike[str],
        *,
        symbols: Sequence[str] | None = None,
        fields: Sequence[str] | None = None,
        rename: Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        sidecars: Sequence[object] | None = None,
        calendar_source: str | PathLike[str] | None = None,
        layout: str | None = None,
        partition_keys: Sequence[str] | None = None,
        custom_fields: Sequence[str] | None = None,
        allow_custom_fields: bool = False,
        cutoff: date | int | str | None = None,
        warmup_start: date | int | str | None = None,
        data_range: tuple[date | int | str, date | int | str] | None = None,
        market: str = "CN",
        scope: str = "research",
    ) -> AlfarsLab: ...
    @classmethod
    def from_dataframe(
        cls,
        df: object,
        *,
        symbols: Sequence[str] | None = None,
        calendar_dates: Sequence[date | int | str] | None = None,
        rename: Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        sidecars: Sequence[object] | None = None,
        custom_fields: Sequence[str] | None = None,
        allow_custom_fields: bool = True,
        cutoff: date | int | str | None = None,
        warmup_start: date | int | str | None = None,
        data_range: tuple[date | int | str, date | int | str] | None = None,
        market: str = "CN",
        scope: str = "research",
    ) -> AlfarsLab: ...
    @classmethod
    def from_data_spec(
        cls,
        spec: DataSpec,
        *,
        cutoff: date | int | str | None = None,
        warmup_start: date | int | str | None = None,
        data_range: tuple[date | int | str, date | int | str] | None = None,
        cache_dir: str | PathLike[str] | None = None,
        market: str = "CN",
        scope: str = "research",
    ) -> AlfarsLab: ...
    @classmethod
    def from_research_store(
        cls,
        root: str | PathLike[str],
        *,
        schema: str,
        max_key_bytes: int,
        max_record_bytes: int,
        max_records: int,
        max_state_bytes: int,
        max_stale_tmp_entries: int,
        max_task_allocation_bytes: int,
    ) -> AlfarsLab: ...
    def gate(self, request: GateRequest) -> GateReport: ...
    def deploy(self, plan: ReleasePlan) -> DeploymentRecord: ...
    def rollback(self, release_id: str) -> DeploymentRecord: ...
    def telemetry(self) -> list[TelemetryEvent]: ...
    def watchdog(self) -> WatchdogReport: ...
    def incident(self, protocol: IncidentProtocol) -> int: ...
    def set_cutoff(self, dt: date | datetime | int | str) -> None: ...
    def set_data_range(
        self, start: date | datetime | int | str, end: date | datetime | int | str
    ) -> None: ...
    def set_budget(
        self,
        *,
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> None: ...
    @property
    def budget(self) -> dict[str, int | None]: ...
    def set_default_mask(self, mask: str | Factor | None) -> None: ...
    @property
    def default_mask(self) -> str | Factor | None: ...
    def set_execution(self, spec: ExecutionSpec | None) -> None: ...
    @property
    def execution(self) -> ExecutionSpec | None: ...
    def resolve_symbols(self, instruments: Sequence[int]) -> list[str]: ...
    def panel(
        self,
        codes: Sequence[str] | None = None,
        fields: str | Sequence[str] | None = None,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        start: date | int | str | None = None,
        end: date | int | str | None = None,
        cutoff: date | int | str | None = None,
        adjusted: bool = True,
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> dict[str, object]: ...
    def backtest(
        self,
        target: object,
        *,
        dates: Sequence[date | int | str] | None = None,
        codes: Sequence[str] | None = None,
        optimizer: BookSpec | None = None,
        exec: ExecutionSpec | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        top_k: int | None = None,
        top_hold: int | None = None,
        rebalance_every: int = 1,
        warmup: int = 1,
        min_score: float | None = None,
        fallback: str | None = None,
        tier: Literal["t1", "t2"] = "t2",
        mode: Literal["auto", "long_only", "signed"] = "auto",
        execution: Literal["vwap", "open", "close"] = "vwap",
        fee: float | None = None,
        slippage: float | None = None,
        buy_fee: float | None = None,
        sell_fee: float | None = None,
        buy_slippage: float | None = None,
        sell_slippage: float | None = None,
        fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None = None,
        booksize: float = 1.0,
        sizing: Literal["booksize", "nav"] | None = None,
        allow_cash: bool = False,
        tradable: bool = True,
        limit_rule: Literal["auto", "columns_only", "cn_cb_pit", "cn_ashare_pit", "none"] = "auto",
        lot_size: int | None = None,
        slippage_model: Literal["flat", "sqrt_impact"] = "flat",
        impact_bps: float = 0.0,
        adv_floor: float = 100.0,
        adv_field: str | None = None,
        min_trade_delta: float = 0.0,
        outside_participation: object | None = None,
        universe: str | None = None,
        cutoff: date | int | str | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        lot_rounding: Literal["floor", "nearest", "greedy_topup"] = ...,
        extra_lag_sessions: int = ...,
        contract_multiplier: float | str | Mapping[str, float] | None = ...,
        min_commission: float = ...,
    ) -> BacktestResult: ...
    def benchmark(
        self,
        mask: str | Factor | None = ...,
        *,
        method: Literal["equal_weight", "weighted"] = "equal_weight",
        weights: str | Factor | NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        execution: Literal["vwap", "open", "close"] = "vwap",
        tradable: bool = False,
        cutoff: date | int | str | None = None,
    ) -> BacktestResult: ...
    def backtest_many(
        self,
        targets: Mapping[str, object],
        *,
        exec: ExecutionSpec | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        benchmark: BacktestResult | None = None,
        **kwargs: object,
    ) -> BacktestComparison: ...
    def run_pipeline(
        self,
        pipeline: Pipeline,
        *,
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        inference_window: tuple[date | int | str, date | int | str] | None = None,
        max_threads: int | None = None,
        run_backtest: bool = True,
    ) -> PipelineRun: ...
    def run_pipelines(
        self,
        pipelines: Mapping[str, Pipeline],
        *,
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        inference_window: tuple[date | int | str, date | int | str] | None = None,
        benchmark: BacktestResult | str | None = None,
        benchmark_name: str = "benchmark",
        max_threads: int | None = None,
        run_backtest: bool = True,
    ) -> PipelineComparison: ...
    def predict_live(
        self,
        pipeline: Pipeline,
        *,
        as_of: date | int | str | None = None,
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        current_weights: object | None = None,
        optimizer: BookSpec | None = None,
        mask: str | Factor | None = ...,
        refit_mode: Literal["anchored_cadence", "fixed_fit_window", "latest_expanding"] = "anchored_cadence",
        unknown_initial_policy: Literal["error", "warn", "ignore"] = "error",
        max_threads: int | None = None,
    ) -> LivePrediction: ...
    def audit_truncation(
        self,
        pipeline: Pipeline | Callable[[AlfarsLab], Factor | Mapping[str, Factor]] | None = None,
        *,
        trunc_dates: Sequence[date | int | str],
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        inference_window: tuple[date | int | str, date | int | str] | None = None,
        tol: float = 0.0,
        max_threads: int | None = None,
        universes: Sequence[str] | Literal["all"] | None = None,
    ) -> TruncationAuditReport: ...
    def run_pseudo_prod(
        self,
        pipeline: Pipeline,
        *,
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        initial_cash: float = 100_000.0,
        matching: Literal["bar", "snapshot", "lob"] = "bar",
        matching_source: Any | None = None,
        lot_rounding: Literal["floor", "nearest", "greedy_topup"] | None = None,
        sell_before_buy: bool = True,
        refit_mode: Literal["anchored_cadence", "fixed_fit_window", "latest_expanding"] = "anchored_cadence",
        execution: ExecutionSpec | None = None,
        matching_symbol_field: str | None = None,
    ) -> PseudoProdResult: ...
    def audit_parity(
        self,
        pipeline: Pipeline,
        *,
        fit_window: tuple[date | int | str, date | int | str] | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        initial_cash: float = 100_000.0,
        lot_rounding: Literal["floor", "nearest", "greedy_topup"] | None = None,
        sell_before_buy: bool = True,
        refit_mode: Literal["anchored_cadence", "fixed_fit_window", "latest_expanding"] = "anchored_cadence",
        execution: ExecutionSpec | None = None,
        max_threads: int | None = None,
    ) -> dict[str, Any]: ...
    def configure_trial_ledger(self, config: TrialLedgerConfig | None) -> None: ...
    def configure_factor_warehouse(
        self,
        config: FactorWarehouseConfig | str | PathLike[str] | None = None,
        *,
        asset_class: str | None = None,
        is_val_max_date: date | int | str | None = None,
        fdr_method: str | None = None,
        fdr_alpha: float | None = None,
        minimum_effect: float | None = None,
        desired_power: float | None = None,
        min_monotonicity: float | None = None,
        min_coverage: float | None = None,
        min_finite_ratio: float | None = None,
        require_truncation_audit: bool | None = None,
        actor: str | None = None,
        family: str | None = None,
        groups: int | None = None,
        ic_horizon: int | None = None,
        ic_horizons: Sequence[int] | None = None,
        execution: str | None = None,
    ) -> None: ...
    @property
    def factor_warehouse_config(self) -> FactorWarehouseConfig | None: ...
    @property
    def trial_ledger_mode(self) -> str: ...
    def record_factor_trial(
        self,
        *,
        scope_window: tuple[date | int | str, date | int | str],
        label_spec: str,
        expr_hash: str,
        factor_name: str,
        mean_ic: float,
        hac_t: float,
        p_value: float,
        dataset_fingerprint: str | None = None,
    ) -> bool: ...
    def query_factor_ledger(
        self,
        *,
        scope_window: tuple[date | int | str, date | int | str] | None = None,
    ) -> FactorLedgerReport: ...
    def record_strategy_trial(
        self,
        *,
        scope_window: tuple[date | int | str, date | int | str],
        pipeline_fingerprint: str,
        exec_fingerprint: str,
        strategy_name: str,
        sharpe_ann: float,
        daily_dates: Sequence[date | int | str],
        daily_returns: Sequence[float],
        skewness: float = 0.0,
        excess_kurtosis: float = 0.0,
        dataset_fingerprint: str | None = None,
    ) -> bool: ...
    def query_strategy_ledger(
        self,
        *,
        scope_window: tuple[date | int | str, date | int | str] | None = None,
    ) -> StrategyLedgerReport: ...
    def record_test_unseal(
        self,
        *,
        scope_window: tuple[date | int | str, date | int | str],
        strategy_fingerprint: str,
        pre_registered_gate_meta: str = "",
    ) -> int: ...
    def query_test_unseals(self) -> dict[str, object]: ...
    def backtest_quantiles(
        self,
        signal: object,
        *,
        groups: int = 10,
        rebalance_every: int = 1,
        warmup: int | Literal["auto"] | None = None,
        active_start: date | int | str | None = None,
        oos_start: date | int | str | None = None,
        include_reverse_ls: bool = False,
        ic_horizon: int = 1,
        ic_horizons: Sequence[int] | None = None,
        ic_only: bool = False,
        return_series: bool = False,
        execution: Literal["vwap", "open", "close"] = "vwap",
        fee: float | None = None,
        slippage: float | None = None,
        buy_fee: float | None = None,
        sell_fee: float | None = None,
        buy_slippage: float | None = None,
        sell_slippage: float | None = None,
        fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None = None,
        booksize: float = 1.0,
        tradable: bool = True,
        cutoff: date | int | str | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        role_thresholds: Mapping[str, float] | None = None,
        mr_bootstrap_reps: int = 0,
        mr_block_len: float = 10.0,
        mr_seed: int = 42,
        min_obs_policy: Literal["raise", "skip_day"] = "raise",
    ) -> QuantileReport: ...
    def backtest_quantiles_many(
        self,
        factors: Mapping[str, object] | Sequence[tuple[str, object]],
        *,
        groups: int = 10,
        rebalance_every: int = 1,
        warmup: int | Literal["auto"] | None = None,
        active_start: date | int | str | None = None,
        oos_start: date | int | str | None = None,
        include_reverse_ls: bool = False,
        ic_horizon: int = 1,
        ic_horizons: Sequence[int] | None = None,
        ic_only: bool = False,
        return_series: bool = False,
        execution: Literal["vwap", "open", "close"] = "vwap",
        fee: float | None = None,
        slippage: float | None = None,
        buy_fee: float | None = None,
        sell_fee: float | None = None,
        buy_slippage: float | None = None,
        sell_slippage: float | None = None,
        fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None = None,
        booksize: float = 1.0,
        tradable: bool = True,
        cutoff: date | int | str | None = None,
        max_bytes: int | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        role_thresholds: Mapping[str, float] | None = None,
        mr_bootstrap_reps: int = 0,
        mr_block_len: float = 10.0,
        mr_seed: int = 42,
        ignore_failures: bool = False,
        min_obs_policy: Literal["raise", "skip_day"] = "raise",
        ledger_scope: tuple[Any, Any] | None = None,
        ledger_horizon: int | None = None,
    ) -> QuantileReportCollection: ...
    def set_universe(self, filter: str | None = None) -> None: ...
    @property
    def universe(self) -> UniverseNS: ...
    @property
    def data(self) -> DataNS: ...
    @property
    def factor(self) -> FactorNS: ...
    @property
    def strat(self) -> StratNS: ...
    @property
    def opt(self) -> OptNS: ...
    @property
    def cluster(self) -> ClusterNS: ...
    @property
    def ml(self) -> MlNS: ...
    @property
    def epoch(self) -> EpochView | None: ...

class FactorCandidate:
    """Declarative factor expression candidate with provenance metadata."""
    def __init__(
        self,
        name: str,
        expression: str,
        *,
        universe: str = "default",
        direction: str = "long",
        tags: list[str] | None = None,
        market: str = "CN",
        supersedes: str | None = None,
        revision_reason: str | None = None,
        role: Literal["alpha", "context"] = "alpha",
        pillar: str | None = None,
        hypothesis: str | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def expression(self) -> str: ...
    @property
    def universe(self) -> str: ...
    @property
    def direction(self) -> str: ...
    @property
    def tags(self) -> list[str]: ...
    @property
    def market(self) -> str: ...
    @property
    def supersedes(self) -> str | None: ...
    @property
    def revision_reason(self) -> str | None: ...
    @property
    def role(self) -> Literal["alpha", "context"]: ...
    @property
    def pillar(self) -> str | None: ...
    @property
    def hypothesis(self) -> str | None: ...

class FactorReservation:
    """Deterministic identity reservation receipt returned after reserving a FactorCandidate."""
    @property
    def candidate_id(self) -> str: ...
    @property
    def definition_id(self) -> str: ...
    @property
    def release_id(self) -> str: ...
    @property
    def factor_id(self) -> int: ...
    @property
    def existing_definition_alias(self) -> bool: ...

class FactorResearchProfile:
    """Frozen research-family policy, walk-forward fold, and capacity profile for factor evaluation."""
    @property
    def family_alias(self) -> str: ...
    @property
    def family_description(self) -> str: ...
    @property
    def market(self) -> str: ...
    @property
    def universe(self) -> str: ...
    @property
    def fdr_method(self) -> Literal["bh", "by"]: ...
    @property
    def fdr_alpha(self) -> float: ...
    @property
    def minimum_effect(self) -> float: ...
    @property
    def desired_power(self) -> float: ...
    @property
    def actor(self) -> str: ...
    @property
    def window(self) -> tuple[str, str]: ...
    @property
    def folds(self) -> list[tuple[tuple[str, str], tuple[str, str]]]: ...
    @property
    def final_holdout(self) -> tuple[str, str]: ...
    @property
    def bins(self) -> int: ...
    @property
    def booksize(self) -> float: ...
    @property
    def capacity_booksize(self) -> float: ...
    @property
    def participation_cap(self) -> float: ...
    @property
    def max_task_allocation_bytes(self) -> int: ...
    @property
    def deterministic_fingerprint(self) -> str: ...

class DistributedTaskLimits:
    """Explicit memory, payload, worker, and batch resource ceilings for distributed research waves."""
    def __init__(
        self,
        max_manifest_members: int,
        max_manifest_bytes: int,
        max_snapshot_bytes: int,
        max_wave_tasks: int,
        max_workers: int,
        max_task_inputs: int,
        max_directed_candidates: int,
        max_json_depth: int,
        max_task_bytes: int,
        max_checkpoint_bytes: int,
        max_result_bytes: int,
        max_transfer_blob_bytes: int,
        max_lease_batch: int,
        max_concurrent_tasks_per_worker: int,
        max_task_allocation_bytes: int,
    ) -> None: ...
    @property
    def max_manifest_members(self) -> int: ...
    @property
    def max_manifest_bytes(self) -> int: ...
    @property
    def max_snapshot_bytes(self) -> int: ...
    @property
    def max_wave_tasks(self) -> int: ...
    @property
    def max_workers(self) -> int: ...
    @property
    def max_task_inputs(self) -> int: ...
    @property
    def max_directed_candidates(self) -> int: ...
    @property
    def max_json_depth(self) -> int: ...
    @property
    def max_task_bytes(self) -> int: ...
    @property
    def max_checkpoint_bytes(self) -> int: ...
    @property
    def max_result_bytes(self) -> int: ...
    @property
    def max_transfer_blob_bytes(self) -> int: ...
    @property
    def max_lease_batch(self) -> int: ...
    @property
    def max_concurrent_tasks_per_worker(self) -> int: ...
    @property
    def max_task_allocation_bytes(self) -> int: ...

class MiningWaveSpec:
    """Content-addressed specification for a distributed factor-mining wave."""
    def __init__(
        self,
        research_namespace: str,
        profile: FactorResearchProfile,
        research_scope_id: str,
        data_snapshot_id: str,
        discovery_requests: Sequence[MineConfig],
        limits: DistributedTaskLimits,
    ) -> None: ...
    @property
    def format_version(self) -> int: ...
    @property
    def spec_id(self) -> str: ...
    @property
    def research_namespace(self) -> str: ...
    @property
    def profile(self) -> FactorResearchProfile: ...
    @property
    def research_scope_id(self) -> str: ...
    @property
    def data_snapshot_id(self) -> str: ...
    @property
    def discovery_requests(self) -> tuple[MineConfig, ...]: ...
    @property
    def limits(self) -> DistributedTaskLimits: ...

class MiningWave:
    """Live or completed distributed factor-mining wave state snapshot."""
    @property
    def format_version(self) -> int: ...
    @property
    def id(self) -> str: ...
    @property
    def spec_id(self) -> str: ...
    @property
    def sequence(self) -> int: ...
    @property
    def state(
        self,
    ) -> Literal[
        "draft",
        "discovering",
        "discovery_closed",
        "admitting",
        "published",
        "aborted",
    ]: ...
    @property
    def coordinator_generation(self) -> int: ...
    @property
    def profile_fingerprint(self) -> str: ...
    @property
    def research_scope_id(self) -> str: ...
    @property
    def data_snapshot_id(self) -> str: ...
    @property
    def discovery_task_count(self) -> int: ...
    @property
    def discovery_completed_task_count(self) -> int: ...
    @property
    def directed_candidate_count(self) -> int: ...
    @property
    def terminal_error(
        self,
    ) -> (
        Literal[
            "invalid_request",
            "unsupported_version",
            "unsupported_capability",
            "authentication_failed",
            "scope_mismatch",
            "not_found",
            "integrity",
            "resource_limit",
            "authority_busy",
            "authority_binding_mismatch",
            "coordinator_unavailable",
            "lease_expired",
            "stale_session",
            "stale_generation",
            "stale_fence",
            "invalid_result",
            "nondeterministic_result",
            "conflict",
            "internal",
        ]
        | None
    ): ...
    @property
    def warehouse_batch_id(self) -> str | None: ...
    @property
    def created_at(self) -> datetime: ...
    @property
    def updated_at(self) -> datetime: ...

class ResearchWorkerSession:
    """Registered distributed research worker session and build-provenance record."""
    @property
    def format_version(self) -> int: ...
    @property
    def worker_id(self) -> str: ...
    @property
    def node_name(self) -> str: ...
    @property
    def session_id(self) -> str: ...
    @property
    def coordinator_generation(self) -> int: ...
    @property
    def state(self) -> Literal["active", "draining", "offline"]: ...
    @property
    def code_git_hash(self) -> str: ...
    @property
    def cargo_lock_sha256(self) -> str: ...
    @property
    def rustc_semver(self) -> str: ...
    @property
    def feature_fingerprint(self) -> str: ...
    @property
    def binary_sha256(self) -> str: ...
    @property
    def operating_system(self) -> Literal["linux", "windows"]: ...
    @property
    def architecture(self) -> Literal["x86_64"]: ...
    @property
    def pointer_width(self) -> int: ...
    @property
    def compute(self) -> Literal["cpu"]: ...
    @property
    def capabilities(self) -> list[Literal["cpu_mine_data_cache_v1"]]: ...
    @property
    def registered_at(self) -> datetime: ...

class ResearchWorkerDrainReceipt:
    """Receipt confirming graceful task drain and state transition for a research worker session."""
    @property
    def format_version(self) -> int: ...
    @property
    def worker_id(self) -> str: ...
    @property
    def session_id(self) -> str: ...
    @property
    def state(self) -> Literal["active", "draining", "offline"]: ...
    @property
    def active_task_count(self) -> int: ...
    @property
    def released_task_count(self) -> int: ...
    @property
    def at(self) -> datetime: ...

class GateRequest:
    """Operational governance gate evaluation request specifying a gate kind and input keys."""
    def __init__(self, kind: str, inputs: list[str]) -> None: ...
    @property
    def kind(self) -> str: ...
    @property
    def inputs(self) -> list[str]: ...

class GateReport:
    """Deterministic verdict and check breakdown emitted by ``AlfarsLab.gate``."""
    @property
    def request(self) -> GateRequest: ...
    @property
    def verdict(self) -> str: ...
    @property
    def checks(self) -> list[PreflightCheck]: ...
    @property
    def at(self) -> int: ...

class PreflightCheck:
    """Single named pass/warn/fail check entry inside a gate, preflight, or watchdog report."""
    @property
    def name(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def detail(self) -> str: ...

class ReleasePlan:
    """Version-bound deployment plan binding release/config versions, window, steps, and rollback."""
    def __init__(
        self,
        release_id: str,
        version: str,
        config_version: str,
        target: str,
        window: tuple[date | datetime | int | str, date | datetime | int | str],
        shadow: bool = False,
        takeover_steps: list[tuple[str, str]] | None = None,
        rollback: tuple[str, list[str], str] | None = None,
        approval: int | None = None,
    ) -> None: ...
    @property
    def release_id(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def config_version(self) -> str: ...
    @property
    def target(self) -> str: ...
    @property
    def shadow(self) -> bool: ...
    @property
    def takeover_steps(self) -> list[tuple[str, str, str]]: ...
    @property
    def window(self) -> tuple[str, str]: ...
    @property
    def rollback(self) -> tuple[str, list[str], str]: ...
    @property
    def approval(self) -> int | None: ...

class DeploymentRecord:
    """Immutable audited deployment or rollback record emitted by ``AlfarsLab.deploy`` / ``rollback``."""
    @property
    def release_id(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def config_version(self) -> str: ...
    @property
    def env_diff(self) -> str | None: ...
    @property
    def at(self) -> int: ...
    @property
    def audit_id(self) -> int: ...

class WatchdogReport:
    """Liveness health report emitted by ``AlfarsLab.watchdog``."""
    @property
    def self_ok(self) -> bool: ...
    @property
    def checks(self) -> list[PreflightCheck]: ...
    @property
    def at(self) -> int: ...

class TelemetryEvent:
    """Timestamped operational telemetry metric sample emitted by ``AlfarsLab.telemetry``."""
    @property
    def at(self) -> int: ...
    @property
    def kind(self) -> str: ...
    @property
    def module(self) -> str: ...
    @property
    def metric(self) -> str: ...
    @property
    def value(self) -> float: ...

class IncidentProtocol:
    """Mid-session incident response protocol recorded via ``AlfarsLab.incident``."""
    def __init__(
        self,
        protocol_id: str,
        trigger: str,
        disposition: str,
        steps: list[str],
        audit_id: int = 0,
    ) -> None: ...
    @property
    def protocol_id(self) -> str: ...
    @property
    def trigger(self) -> str: ...
    @property
    def disposition(self) -> str: ...
    @property
    def steps(self) -> list[str]: ...
    @property
    def audit_id(self) -> int: ...

class StratNS:
    def research_lgbm(
        self,
        factors: (
            Sequence[
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str
            ]
            | Mapping[
                str,
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str,
            ]
        ),
        *,
        fit_window: tuple[date | int | str, date | int | str],
        inference_window: tuple[date | int | str, date | int | str],
        cadence_days: int = 20,
        refit_cadence: str | None = None,
        n_estimators: int = 64,
        label: str | None = None,
        mask: str | Factor | None = None,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        lgbm_params: Mapping[str, object] | None = None,
        monotone_constraints: Mapping[str, int] | Sequence[int] | None = None,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "none",
        post_zscore: bool = False,
        include_model_text: bool = False,
        sample_weight_expr: str | None = None,
        eval_frac: float | None = None,
        early_stopping_rounds: int | None = None,
        train_stride: int = 1,
        ndcg_truncation: int | None = None,
        max_threads: int | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> StratLgbmResearch: ...
    def research_neural(
        self,
        factors: (
            Sequence[
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | StratNeuralResearch
                | OnlineExpertResult
                | str
            ]
            | Mapping[
                str,
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | StratNeuralResearch
                | OnlineExpertResult
                | str,
            ]
        ),
        *,
        fit_window: tuple[date | int | str, date | int | str],
        inference_window: tuple[date | int | str, date | int | str],
        cadence_days: int = 20,
        refit_cadence: str | None = None,
        model_kind: Literal["conditioned_mlp", "causal_conv_transformer"] = "conditioned_mlp",
        projection: Literal["none", "intercept_only", "basis_matrix"] = "none",
        basis_exprs: Sequence[str] | None = None,
        macro_exprs: Sequence[str] | None = None,
        loss: str | Mapping[str, object] | None = None,
        hidden_dims: Sequence[int] | None = None,
        macro_lstm_hidden: int = 0,
        d_model: int = 16,
        n_heads: int = 2,
        conv_kernel: int = 3,
        seq_len: int = 8,
        dropout: float = 0.0,
        epochs: int = 20,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seeds: Sequence[int] | None = None,
        grad_clip_norm: float | None = 1.0,
        label: str | None = None,
        mask: str | Factor | None = ...,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "cs_rank",
        post_zscore: bool = False,
        max_threads: int | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> StratNeuralResearch: ...
    def research_online(
        self,
        factors: (
            Sequence[
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str
            ]
            | Mapping[
                str,
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str,
            ]
        ),
        *,
        fit_window: tuple[date | int | str, date | int | str],
        inference_window: tuple[date | int | str, date | int | str] | None = None,
        method: Literal["fixed_share", "discounted_mwu"] = "fixed_share",
        eta: float = 1.0,
        alpha_share: float = 0.05,
        discount: float = 0.98,
        loss: Literal["rank_ic"] = "rank_ic",
        label: str | None = None,
        mask: str | Factor | None = ...,
        purge_gap: int | None = None,
        min_obs: int = 5,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "none",
        post_zscore: bool = False,
        max_bytes: int | None = None,
        max_threads: int | None = None,
    ) -> OnlineExpertResult: ...
    def research_linear(
        self,
        features: (
            Sequence[
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str
            ]
            | Mapping[
                str,
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str,
            ]
        ),
        *,
        model: Literal[
            "ols",
            "ridge",
            "ridge_cv",
            "lasso",
            "lasso_cv",
            "elastic_net",
            "elastic_net_cv",
            "equal_weight",
        ] = "lasso_cv",
        label: str | None = "cs_rank_gauss(fwd_ret(vwap, 5))",
        mask: str | Factor | None = None,
        fit_window: tuple[date | int | str, date | int | str],
        inference_window: tuple[date | int | str, date | int | str],
        cadence_days: int = 20,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        alpha: float | None = None,
        alphas: Sequence[float] | None = None,
        l1_ratio: float = 0.5,
        cv_folds: int = 5,
        positive: bool = False,
        fit_intercept: bool = False,
        l1_normalize: bool = False,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "cs_rank",
        impute: Literal["zero", "median", "drop"] = "zero",
        post_zscore: bool = False,
        weights: Mapping[str, float] | Sequence[float] | None = None,
        min_feature_weight: float | None = None,
        max_feature_weight: float | None = None,
        max_threads: int | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> StratLinearResearch: ...
    def preview(
        self,
        factors: (
            Sequence[
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str
            ]
            | Mapping[
                str,
                Factor
                | StratPreview
                | StratLgbmResearch
                | StratLinearResearch
                | OnlineExpertResult
                | str,
            ]
        ),
        *,
        method: Literal[
            "equal_weight", "rank_average", "zscore_average", "rank_gauss_average"
        ] = "rank_average",
        weights: Sequence[float] | Mapping[str, float] | None = None,
        mask: str | Factor | None = None,
        missing_policy: Literal["renormalize", "zero", "drop"] = "renormalize",
        max_task_allocation_bytes: int | None = None,
    ) -> StratPreview: ...

class OptNS:
    def backtest(
        self,
        research: (
            StratLgbmResearch
            | StratLinearResearch
            | OnlineExpertResult
            | StratPreview
            | Factor
            | OptResult
            | str
        ),
        start: date | int | str | None = None,
        end: date | int | str | None = None,
        max_task_allocation_bytes: int | None = None,
        *,
        spec: BookSpec | None = None,
        execution: Literal["vwap", "open", "close"] = "vwap",
        fee: float | None = None,
        slippage: float | None = None,
        buy_fee: float | None = None,
        sell_fee: float | None = None,
        buy_slippage: float | None = None,
        sell_slippage: float | None = None,
        fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None = None,
        booksize: float = 1.0,
        tradable: bool = True,
        limit_rule: Literal["auto", "columns_only", "cn_cb_pit", "cn_ashare_pit", "none"] = "auto",
        lot_size: int | None = None,
        slippage_model: Literal["flat", "sqrt_impact"] = "flat",
        impact_bps: float = 0.0,
        adv_floor: float = 100.0,
        adv_field: str | None = None,
        min_trade_delta: float = 0.0,
        cutoff: date | int | str | None = None,
        max_threads: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        lot_rounding: Literal["floor", "nearest", "greedy_topup"] | None = ...,
        extra_lag_sessions: int = ...,
    ) -> BacktestResult: ...
    def daily_styles(
        self,
        universe: str,
        rebalance_at: date | datetime | int | str,
        declaration: DailyStyleDeclaration | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> DailyStyleReport: ...
    def daily_styles_many(
        self,
        universe: str,
        rebalance_at: Sequence[date | datetime | int | str],
        declaration: DailyStyleDeclaration | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> list[DailyStyleReport]: ...
    def pure_style_portfolios(
        self,
        universe: str,
        at: date | datetime | int | str,
        declaration: DailyStyleDeclaration | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> PureStylePortfolioReport: ...
    def solve_kkt(
        self,
        alpha: object,
        h_prev: object,
        lb: object,
        ub: object,
        *,
        gamma: float = 10.0,
        turnover_l1: float = 0.45,
        group_ids: object | None = None,
        max_group_weight: float | None = None,
        max_turnover_1way: float | None = None,
        min_pos_weight: float = 0.0,
        target_sum: float = 1.0,
    ) -> NDArray[np.float64]: ...
    def optimize(
        self,
        target: (
            Factor
            | StratPreview
            | StratLinearResearch
            | StratLgbmResearch
            | OnlineExpertResult
            | str
        ),
        *,
        spec: BookSpec | None = None,
        optimizer: BookSpec | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        at: date | int | str | None = None,
        initial_weights: object | None = None,
        unknown_initial_policy: Literal["error", "ignore"] = "error",
        solver: Literal["kkt", "qp", "admm", "erc", "risk_budget"] = "kkt",
        mode: Literal["long_only", "market_neutral", "signed"] = "long_only",
        mask: str | Factor | None = None,
        alpha_transform: Literal["none", "zscore", "zscore_clip", "rank"] = "none",
        gamma: float = 10.0,
        covariance: Literal["none", "diagonal", "ledoit_wolf", "sample", "ewma", "factor_model"] = "none",
        cov_lookback: int = 60,
        cov_min_obs: int = 20,
        cov_halflife: float = 60.0,
        cov_diag_shrink: float = 0.10,
        risk_aversion: float = 1.0,
        regularization_l2: float = 1e-4,
        turnover_l1: float = 0.0,
        turnover_l2: float = 0.0,
        max_weight: float | str | Factor | None = None,
        min_weight: float | str | Factor | None = None,
        gross_limit: float | str | Factor | Mapping[object, float] | Sequence[float] | None = None,
        adv: str | Factor | None = None,
        aum: float | None = None,
        adv_cap_frac: float = 0.10,
        group: str | Mapping[str, str | int] | None = None,
        group_neutral: bool = False,
        max_group_weight: float | None = None,
        styles: Sequence[str | Factor] | Mapping[str, str | Factor] | str | None = None,
        style_neutral: bool = False,
        style_bounds: float | Mapping[str, float] | None = None,
        benchmark_weights: str | Factor | Sequence[float] | None = None,
        active_risk: bool | None = None,
        max_active_weight: float | None = None,
        group_active_bound: float | None = None,
        max_off_benchmark_weight: float | None = None,
        max_ex_ante_te: float | None = None,
        factor_ridge_lambda: float | None = None,
        factor_shrinkage: float | None = None,
        admm_rho: float | None = None,
        admm_omega: float | None = None,
        admm_fallback_clarabel: bool | None = None,
        net_bounds: tuple[float, float] | Sequence[float] | None = None,
        risk_budgets: str | Factor | Mapping[str, float] | Sequence[float] | None = None,
        group_risk_budgets: Mapping[str | int, float] | None = None,
        max_turnover_1way: float | None = None,
        min_pos_weight: float = 0.0,
        target_sum: float | str | Factor | Mapping[object, float] | Sequence[float] | None = None,
        rebalance_every: int = 1,
        rebalance_anchor: date | int | str | None = None,
        drift_band: float | None = None,
        max_hold_days: int | None = None,
        ramp_daily_deploy: float = 1.0,
        disqualified_policy: Literal["force_exit", "hold"] = "force_exit",
        solver_tol: float = 1e-9,
        solver_max_iter: int = 200,
        cutoff: date | int | str | None = None,
        max_threads: int | None = None,
        max_task_allocation_bytes: int | None = None,
    ) -> OptResult: ...

class PureStylePortfolioReport:
    @property
    def styles(self) -> DailyStyleReport: ...
    @property
    def industries(self) -> list[str]: ...
    @property
    def industry_names(self) -> list[str]: ...
    @property
    def regression_weights(self) -> list[float]: ...
    @property
    def weights(self) -> NDArray[np.float64]: ...
    @property
    def style_exposures(self) -> NDArray[np.float64]: ...
    @property
    def industry_exposures(self) -> NDArray[np.float64]: ...
    @property
    def net_weights(self) -> list[float]: ...
    @property
    def gross_weights(self) -> list[float]: ...
    @property
    def singular_values(self) -> list[float]: ...
    @property
    def max_exposure_error(self) -> float: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...

class DailyStyleDeclaration:
    def __init__(
        self,
        *,
        beta_lookback_sessions: int = 252,
        beta_minimum_observations: int = 50,
        momentum_lookback_sessions: int = 252,
        momentum_skip_sessions: int = 21,
        liquidity_sessions: int = 21,
        winsorize_quantile: float | None = 0.01,
        verified_suspensions: bool = False,
        suspension_warmup_sessions: int = 0,
        estimate_ipo_momentum: bool = False,
        clip_suspended_zero_liquidity: bool = False,
        descriptors: Sequence[str] | None = None,
        market_tz: str | None = None,
    ) -> None: ...
    @property
    def beta_lookback_sessions(self) -> int: ...
    @property
    def beta_minimum_observations(self) -> int: ...
    @property
    def momentum_lookback_sessions(self) -> int: ...
    @property
    def momentum_skip_sessions(self) -> int: ...
    @property
    def liquidity_sessions(self) -> int: ...
    @property
    def winsorize_quantile(self) -> float | None: ...
    @property
    def verified_suspensions(self) -> bool: ...
    @property
    def suspension_warmup_sessions(self) -> int: ...
    @property
    def estimate_ipo_momentum(self) -> bool: ...
    @property
    def clip_suspended_zero_liquidity(self) -> bool: ...
    @property
    def descriptors(self) -> list[str]: ...
    @property
    def market_tz(self) -> str: ...

class DailyStyleReport:
    @property
    def at(self) -> datetime: ...
    @property
    def observation_end(self) -> date: ...
    @property
    def asset_keys(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def style_names(self) -> list[str]: ...
    @property
    def raw_values(self) -> NDArray[np.float64]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def missing_reasons(self) -> list[list[str | None]]: ...
    @property
    def observation_counts(self) -> NDArray[np.uintp]: ...
    @property
    def suspension_derived_counts(self) -> NDArray[np.uintp]: ...
    @property
    def market_estimated_return_counts(self) -> NDArray[np.uintp]: ...
    @property
    def liquidity_clipped(self) -> NDArray[np.bool_]: ...
    @property
    def declaration(self) -> DailyStyleDeclaration: ...
    @property
    def input_fingerprint(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...

class StratLgbmResearch:
    @property
    def fitted_dates(self) -> list[int]: ...
    @property
    def fitted_values(self) -> NDArray[np.float64]: ...
    @property
    def fitted_missing(self) -> list[list[str | None]]: ...
    @property
    def fitted_summary(self) -> dict[str, object]: ...
    @property
    def catalog_selection(self) -> dict[str, object] | None: ...
    @property
    def library_selection(self) -> dict[str, object] | None: ...
    @property
    def dates(self) -> list[int]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def factor_fingerprints(self) -> list[str]: ...
    @property
    def input_version_fingerprints(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def baseline(self) -> NDArray[np.float64]: ...
    @property
    def labels(self) -> NDArray[np.float64]: ...
    @property
    def missing(self) -> list[list[str | None]]: ...
    @property
    def label_missing(self) -> list[list[str | None]]: ...
    @property
    def label_input_version(self) -> dict: ...
    @property
    def parameters(self) -> dict: ...
    @property
    def windows(self) -> list[dict]: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def symbols(self) -> list[str]: ...
    def to_factor(self, name: str | None = None, *, include_fitted: bool = False) -> Factor: ...
    def to_polars(
        self, *, symbols: list[str] | None = None, include_fitted: bool = False
    ) -> object: ...
    def to_pandas(
        self, *, symbols: list[str] | None = None, include_fitted: bool = False
    ) -> object: ...

class StratLinearResearch:
    @property
    def fitted_dates(self) -> list[int]: ...
    @property
    def fitted_values(self) -> NDArray[np.float64]: ...
    @property
    def fitted_missing(self) -> list[list[str | None]]: ...
    @property
    def fitted_summary(self) -> dict[str, object]: ...
    @property
    def dates(self) -> list[int]: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def factor_fingerprints(self) -> list[str]: ...
    @property
    def input_version_fingerprints(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def baseline(self) -> NDArray[np.float64]: ...
    @property
    def labels(self) -> NDArray[np.float64]: ...
    @property
    def missing(self) -> list[list[str | None]]: ...
    @property
    def label_missing(self) -> list[list[str | None]]: ...
    @property
    def label_input_version(self) -> dict: ...
    @property
    def parameters(self) -> dict: ...
    @property
    def windows(self) -> list[dict]: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...
    def to_factor(self, name: str | None = None, *, include_fitted: bool = False) -> Factor: ...
    def to_polars(
        self, *, symbols: list[str] | None = None, include_fitted: bool = False
    ) -> object: ...
    def to_pandas(
        self, *, symbols: list[str] | None = None, include_fitted: bool = False
    ) -> object: ...

class StratPreview:
    @property
    def method(self) -> str: ...
    @property
    def factor_fingerprints(self) -> list[str]: ...
    @property
    def input_version_fingerprints(self) -> list[str]: ...
    @property
    def dates(self) -> list[int]: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def missing(self) -> list[list[str | None]]: ...
    @property
    def lag_sessions(self) -> int: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...
    def to_factor(self, name: str | None = None) -> Factor: ...
    def to_polars(
        self, *, symbols: list[str] | None = None, align: Literal["lagged", "raw"] = "lagged"
    ) -> object: ...
    def to_pandas(
        self, *, symbols: list[str] | None = None, align: Literal["lagged", "raw"] = "lagged"
    ) -> object: ...

class ExposurePreprocessDeclaration:
    def __init__(
        self,
        winsorize_quantile: float | None = None,
        standardize: bool = False,
    ) -> None: ...
    @property
    def winsorize_quantile(self) -> float | None: ...
    @property
    def standardize(self) -> bool: ...

class LedoitWolfDeclaration:
    def __init__(self, lookback_sessions: int, minimum_observations: int) -> None: ...
    @property
    def lookback_sessions(self) -> int: ...
    @property
    def minimum_observations(self) -> int: ...

class ClarabelSolverDeclaration:
    def __init__(self, tolerance: float, max_iterations: int) -> None: ...
    @property
    def tolerance(self) -> float: ...
    @property
    def max_iterations(self) -> int: ...

class BookSpec:
    """Reusable single-sleeve book construction & portfolio optimization specification.

    Objective conventions (exact 1/2 quadratic scaling):
    - ``solver="kkt"``: ``min (gamma/2) * ||w||_2^2 - alpha^T w + turnover_l1 * ||w - w_prev||_1``
      subject to ``lb <= w <= ub``, ``sum(w) = target_sum``, group caps with glidepath, and
      hard 1-way turnover cap (``max_turnover_1way``).
    - ``solver="qp"`` (Clarabel): ``min (risk_aversion/2) * (w - w_b)^T Sigma (w - w_b)
      + (regularization_l2/2) * ||w - w_b||_2^2 + (turnover_l2/2) * ||w - w_prev||_2^2
      - alpha^T w + turnover_l1 * ||w - w_prev||_1`` subject to ``mode`` (``"long_only"``,
      ``"market_neutral"``, or ``"signed"``), optional group/style neutrality or bands,
      active-risk & ``max_active_weight`` around ``benchmark_weights`` (including
      ``"equal_weight"``), ``net_bounds``, gross limits, and turnover caps.
    - ``solver="erc"`` / ``"risk_budget"``: long-only equal-risk-contribution or risk-budgeting
      portfolio matching ``risk_budgets`` (including ``"equal"`` / ``"equal_group"``) or
      ``group_risk_budgets`` under ``covariance="diagonal"|"ledoit_wolf"|"sample"|"ewma"``.

    Covariance (``Sigma``) & scaling notes:
    - ``Sigma`` is estimated in **daily return variance** units (typically ``~1e-4`` to ``5e-4``,
      daily vol ~1%–2%), whereas ``alpha_transform="rank"`` / ``"zscore_clip"`` produces
      dimensionless ``O(1)`` alpha scores. Scale ``risk_aversion`` accordingly (e.g. ``1e3``–``1e5``
      for ``O(1)`` alpha vs ``1``–``20`` for daily expected return alpha ``~1e-3``).
      ``turnover_l1`` is evaluated in alpha units.
    - ``covariance="ewma"`` uses ``cov_halflife`` (sessions) and variance-preserving diagonal
      shrinkage ``cov_diag_shrink``.

    Rebalancing & hysteresis:
    - Entry/hold hysteresis: pair ``mask="U_entry"`` + ``disqualified_policy="hold"`` with a dynamic
      ``max_weight="where(U_hold, cap, 0.0)"`` (or ``max_weight="where(in_universe('U_hold'), cap, 0.0)"``)
      so registered ``UniverseSpec`` names resolve directly as causal ``1.0 / 0.0`` predicates, held
      assets stay capped by ``max_weight``, and ``!U_hold`` immediately force-exits via ``max_weight == 0.0``.
    - Cadence & drift: ``rebalance_every`` (aligned to ``rebalance_anchor``), ``drift_band``, and
      ``max_hold_days`` control rebalance timing.
    """
    def __init__(
        self,
        *,
        solver: Literal["kkt", "qp", "admm", "erc", "risk_budget"] = "kkt",
        mode: Literal["long_only", "market_neutral", "signed"] = "long_only",
        mask: str | Factor | None = None,
        alpha_transform: Literal["none", "zscore", "zscore_clip", "rank"] = "none",
        gamma: float = 10.0,
        covariance: Literal["none", "diagonal", "ledoit_wolf", "sample", "ewma", "factor_model"] = "none",
        cov_lookback: int = 60,
        cov_min_obs: int = 20,
        cov_halflife: float = 60.0,
        cov_diag_shrink: float = 0.10,
        risk_aversion: float = 1.0,
        regularization_l2: float = 1e-4,
        turnover_l1: float = 0.0,
        turnover_l2: float = 0.0,
        max_weight: float | str | Factor | None = None,
        min_weight: float | str | Factor | None = None,
        gross_limit: float | str | Factor | Mapping[object, float] | Sequence[float] | None = None,
        adv: str | Factor | None = None,
        aum: float | None = None,
        adv_cap_frac: float = 0.10,
        group: str | Mapping[str, str | int] | None = None,
        group_neutral: bool = False,
        max_group_weight: float | None = None,
        styles: Sequence[str | Factor] | Mapping[str, str | Factor] | str | None = None,
        style_neutral: bool = False,
        style_bounds: float | Mapping[str, float] | None = None,
        benchmark_weights: str | Factor | Sequence[float] | None = None,
        active_risk: bool | None = None,
        max_active_weight: float | None = None,
        group_active_bound: float | None = None,
        max_off_benchmark_weight: float | None = None,
        max_ex_ante_te: float | None = None,
        factor_ridge_lambda: float | None = None,
        factor_shrinkage: float | None = None,
        admm_rho: float | None = None,
        admm_omega: float | None = None,
        admm_fallback_clarabel: bool | None = None,
        net_bounds: tuple[float, float] | Sequence[float] | None = None,
        risk_budgets: str | Factor | Mapping[str, float] | Sequence[float] | None = None,
        group_risk_budgets: Mapping[str | int, float] | None = None,
        max_turnover_1way: float | None = None,
        min_pos_weight: float = 0.0,
        target_sum: float | str | Factor | Mapping[object, float] | Sequence[float] | None = None,
        rebalance_every: int = 1,
        rebalance_anchor: date | int | str | None = None,
        drift_band: float | None = None,
        max_hold_days: int | None = None,
        ramp_daily_deploy: float = 1.0,
        disqualified_policy: Literal["force_exit", "hold"] = "force_exit",
        solver_tol: float = 1e-9,
        solver_max_iter: int = 200,
    ) -> None: ...
    @property
    def solver(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def alpha_transform(self) -> str: ...
    @property
    def gamma(self) -> float: ...
    @property
    def covariance(self) -> str: ...
    @property
    def cov_lookback(self) -> int: ...
    @property
    def cov_min_obs(self) -> int: ...
    @property
    def cov_halflife(self) -> float: ...
    @property
    def cov_diag_shrink(self) -> float: ...
    @property
    def risk_aversion(self) -> float: ...
    @property
    def regularization_l2(self) -> float: ...
    @property
    def turnover_l1(self) -> float: ...
    @property
    def turnover_l2(self) -> float: ...
    @property
    def max_weight(self) -> float: ...
    @property
    def min_weight(self) -> float | None: ...
    @property
    def gross_limit(self) -> float | str | list[float] | dict[str, float] | None: ...
    @property
    def aum(self) -> float | None: ...
    @property
    def adv_cap_frac(self) -> float: ...
    @property
    def group_neutral(self) -> bool: ...
    @property
    def max_group_weight(self) -> float | None: ...
    @property
    def style_neutral(self) -> bool: ...
    @property
    def max_turnover_1way(self) -> float | None: ...
    @property
    def min_pos_weight(self) -> float: ...
    @property
    def target_sum(self) -> float | str | list[float] | dict[str, float] | None: ...
    @property
    def rebalance_every(self) -> int: ...
    @property
    def rebalance_anchor(self) -> str | None: ...
    @property
    def drift_band(self) -> float | None: ...
    @property
    def max_hold_days(self) -> int | None: ...
    @property
    def ramp_daily_deploy(self) -> float: ...
    @property
    def disqualified_policy(self) -> str: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def solver_tol(self) -> float: ...
    @property
    def solver_max_iter(self) -> int: ...
    @property
    def benchmark_weights(self) -> str | list[float] | None: ...
    @property
    def active_risk(self) -> bool | None: ...
    @property
    def max_active_weight(self) -> float | None: ...
    @property
    def group_active_bound(self) -> float | None: ...
    @property
    def max_off_benchmark_weight(self) -> float | None: ...
    @property
    def max_ex_ante_te(self) -> float | None: ...
    @property
    def factor_ridge_lambda(self) -> float | None: ...
    @property
    def factor_shrinkage(self) -> float | None: ...
    @property
    def admm_rho(self) -> float | None: ...
    @property
    def admm_omega(self) -> float | None: ...
    @property
    def admm_fallback_clarabel(self) -> bool | None: ...
    @property
    def net_bounds(self) -> tuple[float, float] | None: ...
    @property
    def risk_budgets(self) -> str | dict[str, float] | list[float] | None: ...
    @property
    def group_risk_budgets(self) -> dict[str, float] | None: ...
    def with_mask(self, mask: str | Factor | None) -> BookSpec: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> BookSpec: ...

class OptResult:
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def dates(self) -> list[int]: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def lag_sessions(self) -> int: ...
    @property
    def solver(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def diagnostics(self) -> dict[str, object]: ...
    @property
    def summary(self) -> dict[str, object]: ...
    def to_polars(self, *, non_zero_only: bool = False) -> object: ...
    def to_pandas(self, *, non_zero_only: bool = False) -> object: ...
    def weights_at(
        self,
        day: date | int | str | None = None,
        *,
        non_zero_only: bool = True,
    ) -> dict[str, float]: ...
    def top_holdings(
        self,
        n: int = 10,
        *,
        at: date | int | str | None = None,
        as_polars: bool = True,
    ) -> object: ...
    def trades_from(
        self,
        prev_weights: object,
        *,
        at: date | int | str | None = None,
        min_delta: float = 1e-6,
        as_polars: bool = True,
    ) -> object: ...
    def to_execution_weights(
        self,
        *,
        shift: bool | None = None,
    ) -> NDArray[np.float64]: ...

PositionEntry: TypeAlias = tuple[int, float]
ValuationMarkEntry: TypeAlias = tuple[int, float, float, date, str, str]
ResidualDisposition: TypeAlias = tuple[
    Literal["retry", "replaced", "ending"],
    date | None,
    str | None,
    float | None,
]

class DataSource:
    def __init__(
        self, name: str, kind: str, capabilities: list[str], params: dict[str, str]
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def capabilities(self) -> list[str]: ...

class DataEnv:
    """Data environment declaration.

    `routes` = frequency route table: key = Frequency prefix + "tick" (every
    key optional), value = declared dataset name (physical or composite).
    `default_1d`/`default_tick` are optional aliases of the routes "1d"/"tick"
    keys; when `routes` is omitted it is derived from the two defaults (legacy
    form, migration-period dual semantics). `sources`/`calendar_source`/
    `master_source` stay retrievable after construction. `resolve` dispatches through routes and returns the dataset name;
    an undeclared frequency is a hard error (ValueError).
    """
    def __init__(
        self,
        scope: str,
        sources: list[DataSource],
        default_1d: str | None,
        default_tick: str | None,
        calendar_source: str,
        master_source: str,
        routes: dict[str, str] | None = None,
    ) -> None: ...
    def resolve(self, field: str, frequency: str) -> str: ...
    @property
    def scope(self) -> str: ...
    @property
    def sources(self) -> list[DataSource]: ...
    @property
    def default_1d(self) -> str | None: ...
    @property
    def default_tick(self) -> str | None: ...
    @property
    def calendar_source(self) -> str: ...
    @property
    def master_source(self) -> str: ...
    @property
    def routes(self) -> dict[str, str]: ...

class MineConfig:
    """Canonical expression-mining run request (``MineRunRequest``) for GP or external model search."""
    def __init__(
        self,
        objective: str,
        universe: Sequence[int],
        operators: Sequence[str],
        fields: Sequence[str],
        window: tuple[
            tuple[str, str],
            tuple[str, str],
            tuple[str, str] | None,
        ],
        budget: int,
        max_task_allocation_bytes: int,
        source: Literal["gp", "external_model"],
        external: str | None = None,
    ) -> None: ...
    @property
    def objective(self) -> str: ...
    @property
    def universe(self) -> list[int]: ...
    @property
    def operators(self) -> list[str]: ...
    @property
    def fields(self) -> list[str]: ...
    @property
    def window(
        self,
    ) -> tuple[
        tuple[str, str],
        tuple[str, str],
        tuple[str, str] | None,
    ]: ...
    @property
    def budget(self) -> int: ...
    @property
    def max_task_allocation_bytes(self) -> int: ...
    @property
    def source(self) -> Literal["gp", "external_model"]: ...
    @property
    def external(self) -> str | None: ...
    @property
    def deterministic_fingerprint(self) -> str: ...

class Factor:
    @property
    def id(self) -> int: ...
    @property
    def market(self) -> str: ...
    @property
    def frequency_code(self) -> str: ...
    """the input panel frequency this factor value was computed on
    ("1d" | "1q"); Q1 records carry "1q"."""
    @property
    def mask_fingerprint(self) -> str | None: ...
    """the per-day participation mask fingerprint (None = the run
    carried no mask); participates in the deterministic fingerprint."""
    @property
    def dates(self) -> list[int]: ...
    """Canonical date axis, expressed as trading-day integer values."""
    @property
    def date_strs(self) -> list[str]: ...
    """ISO YYYY-MM-DD date strings corresponding to :attr:`dates`."""
    @property
    def rows(self) -> list[int]: ...
    """Deprecated computed alias of :attr:`dates`."""
    @property
    def instruments(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    """Resolved instrument codes in canonical lexicographical order."""
    @property
    def codes(self) -> list[str]: ...
    """Alias of :attr:`symbols` (canonical lexicographical order)."""
    def to_polars(
        self,
        *,
        symbols: Sequence[str] | None = None,
        align: Literal["lagged", "raw"] = "lagged",
    ) -> object: ...
    def to_pandas(
        self,
        *,
        symbols: Sequence[str] | None = None,
        align: Literal["lagged", "raw"] = "lagged",
    ) -> object: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    """Factor values with shape ``(len(dates), len(instruments))``; missing cells are NaN."""
    @property
    def missing(self) -> list[list[str | None]]: ...
    """Missing-reason plane with the same two-dimensional axes as ``values``."""
    @property
    def datasets(self) -> list[str]: ...
    @property
    def data_versions(self) -> dict[str, str]: ...
    @property
    def dataset(self) -> str: ...
    """Deprecated single-input alias; raises ValueError unless exactly one dataset exists."""
    @property
    def direction(self) -> str: ...
    """factor value instance direction ("long" | "reverse")."""
    @property
    def expression(self) -> str: ...
    """the user-written expression verbatim."""
    @property
    def normalization(self) -> str: ...
    """normalization note (e.g. "neg(expr)")."""
    @property
    def lag_sessions(self) -> int: ...
    @property
    def raw_factor_fingerprint(self) -> str: ...
    @property
    def deterministic_fingerprint(self) -> str: ...
    """instance fingerprint (direction + normalized values)."""

class MineRecommendations:
    """Sealed validation-ranked expression recommendations produced by a mining run."""
    @property
    def recommended(self) -> list[str]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def confidence(self) -> Literal["none", "medium", "high"]: ...
    @property
    def request_fingerprint(self) -> str: ...
    @property
    def execution_fingerprint(self) -> str: ...
    @property
    def input_fingerprint(self) -> str: ...
    @property
    def deterministic_fingerprint(self) -> str: ...
    @property
    def valid(self) -> bool: ...

class ExecutionReconcileReport:
    """Execution reconciliation summary comparing expected vs. realized fills and slippage."""
    @property
    def plan_id(self) -> str: ...
    @property
    def expected_qty(self) -> float: ...
    @property
    def actual_qty(self) -> float: ...
    @property
    def fill_rate(self) -> float: ...
    @property
    def slippage_bps(self) -> float: ...
    @property
    def deviation(self) -> float: ...
    @property
    def format_version(self) -> str: ...
    @property
    def at(self) -> int: ...

class Fill:
    """Executed paper/simulation fill entry carrying instrument id, quantity, price, and fees."""
    @property
    def instrument(self) -> int: ...
    @property
    def filled_qty(self) -> float: ...
    @property
    def price(self) -> float: ...
    @property
    def fees(self) -> float: ...

class AlfarsError(RuntimeError):
    """exception-family root."""

class LookaheadError(AlfarsError):
    """Query point beyond the lane's visibility bound (fail-closed, never
    clamped)."""

class Tearsheet:
    """Zero-dependency Rust-rendered factor/backtest tearsheet with native Jupyter display."""
    def __init__(
        self,
        svg: str,
        html: str | None = None,
        *,
        interactive: bool = False,
    ) -> None: ...
    @property
    def svg(self) -> str: ...
    @property
    def html(self) -> str | None: ...
    @property
    def interactive(self) -> bool: ...
    def save(self, path: str | PathLike[str]) -> object: ...

class QuantileReport(Mapping[str, Any]):
    """Read-only ``Mapping`` quantile backtest report returned by ``lab.backtest_quantiles(...)``."""
    def __init__(
        self,
        data: Mapping[str, Any] | None = None,
        *,
        oos_start: str | None = None,
    ) -> None: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[Any]: ...
    def items(self) -> ItemsView[str, Any]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    def plot(
        self,
        title: str | None = None,
        *,
        ic_source: str = "auto",
        invert: bool | str | None = None,
        oos_start: date | int | str | None = None,
        interactive: bool = False,
        save: str | PathLike[str] | None = None,
        width: int = 1200,
        height: int = 1060,
    ) -> Tearsheet: ...

class QuantileReportCollection(Mapping[str, QuantileReport]):
    """Read-only ``Mapping`` collection of ``QuantileReport`` objects returned by ``lab.backtest_quantiles_many(...)``."""
    def __init__(
        self,
        data: Mapping[str, QuantileReport] | None = None,
    ) -> None: ...
    def __getitem__(self, key: str) -> QuantileReport: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[QuantileReport]: ...
    def items(self) -> ItemsView[str, QuantileReport]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, QuantileReport]: ...
    @property
    def failures(self) -> dict[str, str]: ...
    def summary_table(
        self,
        *,
        ic_source: str = "auto",
        sort_by: str = "ann_icir",
        ascending: bool = False,
        by_abs: bool = False,
        alternative: str = "two-sided",
        as_polars: bool = False,
    ) -> object:
        """Build a sorted factor scoreboard DataFrame.

        Note: cumulative ``bh_q_cum``/``by_q_cum`` columns use conservative two-sided
        TrialLedger p-values even when ``alternative="greater"``.
        """
    def to_polars(
        self,
        *,
        ic_source: str = "auto",
        sort_by: str = "ann_icir",
        ascending: bool = False,
        by_abs: bool = False,
        alternative: str = "two-sided",
    ) -> object: ...
    def to_pandas(
        self,
        *,
        ic_source: str = "auto",
        sort_by: str = "ann_icir",
        ascending: bool = False,
        by_abs: bool = False,
        alternative: str = "two-sided",
    ) -> object: ...
    def top(
        self,
        k: int = 1,
        *,
        by: str = "ann_icir",
        ic_source: str = "auto",
        ascending: bool = False,
        by_abs: bool = False,
        alternative: str = "two-sided",
    ) -> QuantileReport | QuantileReportCollection: ...

class ExecutionSpec:
    """Reusable declarative execution, fee, slippage, lot-rounding, and limit-lock specification."""
    def __init__(
        self,
        tier: Literal["t1", "t2"] = "t2",
        sizing: Literal["booksize", "nav"] | None = None,
        execution: Literal["vwap", "open", "close"] = "vwap",
        fee: float | None = None,
        slippage: float | None = None,
        buy_fee: float | None = None,
        sell_fee: float | None = None,
        buy_slippage: float | None = None,
        sell_slippage: float | None = None,
        fee_schedule: Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None = None,
        booksize: float = 1.0,
        allow_cash: bool = False,
        tradable: bool = True,
        limit_rule: Literal["auto", "columns_only", "cn_cb_pit", "cn_ashare_pit", "none"] = "auto",
        lot_size: int | None = None,
        slippage_model: Literal["flat", "sqrt_impact"] = "flat",
        impact_bps: float = 0.0,
        adv_floor: float = 100.0,
        adv_field: str | None = None,
        min_trade_delta: float = 0.0,
        lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
        extra_lag_sessions: int = 0,
        contract_multiplier: float | str | Mapping[str, float] | None = None,
        min_commission: float = 0.0,
    ) -> None: ...
    @property
    def tier(self) -> Literal["t1", "t2"]: ...
    @property
    def sizing(self) -> Literal["booksize", "nav"] | None: ...
    @property
    def execution(self) -> Literal["vwap", "open", "close"]: ...
    @property
    def fee(self) -> float | None: ...
    @property
    def slippage(self) -> float | None: ...
    @property
    def buy_fee(self) -> float | None: ...
    @property
    def sell_fee(self) -> float | None: ...
    @property
    def buy_slippage(self) -> float | None: ...
    @property
    def sell_slippage(self) -> float | None: ...
    @property
    def fee_schedule(self) -> Literal["constant", "cn_ashare_pit", "cn_cb_pit"] | None: ...
    @property
    def booksize(self) -> float: ...
    @property
    def allow_cash(self) -> bool: ...
    @property
    def tradable(self) -> bool: ...
    @property
    def limit_rule(
        self,
    ) -> Literal["auto", "columns_only", "cn_cb_pit", "cn_ashare_pit", "none"]: ...
    @property
    def lot_size(self) -> int | None: ...
    @property
    def lot_rounding(self) -> Literal["floor", "nearest", "greedy_topup"]: ...
    @property
    def extra_lag_sessions(self) -> int: ...
    @property
    def slippage_model(self) -> Literal["flat", "sqrt_impact"]: ...
    @property
    def impact_bps(self) -> float: ...
    @property
    def adv_floor(self) -> float: ...
    @property
    def adv_field(self) -> str | None: ...
    @property
    def min_trade_delta(self) -> float: ...
    @property
    def contract_multiplier(self) -> float | str | dict[str, float] | None: ...
    @property
    def min_commission(self) -> float: ...
    @property
    def fingerprint(self) -> str: ...
    def replace(self, **overrides: object) -> ExecutionSpec: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ExecutionSpec: ...

class BacktestSpec:
    def __init__(
        self,
        target: object,
        *,
        optimizer: BookSpec | None = None,
        exec: ExecutionSpec | None = None,
        **kwargs: object,
    ) -> None: ...
    @property
    def target(self) -> object: ...
    @property
    def optimizer(self) -> BookSpec | None: ...
    @property
    def exec(self) -> ExecutionSpec | None: ...
    @property
    def kwargs(self) -> dict[str, object]: ...

class BacktestResult(Mapping[str, Any]):
    """Read-only ``Mapping`` backtest result returned by ``lab.backtest(...)`` and ``lab.benchmark(...)``."""
    def __init__(
        self,
        data: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        booksize: float = 1.0,
        compound: bool = True,
    ) -> None: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[Any]: ...
    def items(self) -> ItemsView[str, Any]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    @property
    def cagr(self) -> float | None: ...
    @property
    def sharpe(self) -> float | None: ...
    @property
    def max_drawdown(self) -> float | None: ...
    @property
    def metrics(self) -> dict[str, object]: ...
    def summary_dict(self) -> dict[str, object]: ...
    def slice(
        self,
        start: date | int | str,
        end: date | int | str | None = None,
    ) -> BacktestResult: ...
    def nav_series(self) -> object: ...
    def drawdown_series(self) -> object: ...
    def to_polars(self) -> object:
        """Convert daily time-series to ``polars.DataFrame``.

        Columns: ``trade_date``, ``nav``, ``return``, ``drawdown``, ``turnover`` (2-way ``sum |Δw|``),
        ``turnover_1way`` (``0.5 * turnover``), ``turnover_2way`` (``turnover``), plus optional
        ``cost``, ``n_holdings``, and ``cash_ratio``.
        """
    def to_pandas(self) -> object:
        """Convert daily time-series to ``pandas.DataFrame``, preserving legacy columns
        (``date``, ``returns``, ``nav``, ``pnl``, ``turnover``, ``drawdown``) alongside
        harmonized columns (``trade_date``, ``return``, ``turnover_1way``, ``turnover_2way``).
        """
    def periodic_table(
        self,
        freq: Literal["M", "W", "Y"] = "M",
        *,
        benchmark: BacktestResult | None = None,
        periods_per_year: float = 252.0,
        as_polars: bool = False,
    ) -> object:
        """Compute calendar-aggregated periodic (Monthly ``"M"``, ISO Weekly ``"W"``, or Yearly ``"Y"``) performance table."""
    def monthly_matrix(
        self,
        *,
        as_polars: bool = False,
    ) -> object: ...
    def rolling_metrics(
        self,
        window: int = 63,
        *,
        benchmark: BacktestResult | None = None,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        periods_per_year: float = 252.0,
        as_polars: bool = False,
    ) -> object: ...
    def tearsheet(
        self,
        *,
        benchmark: BacktestResult | None = None,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        ex_best_days: int = 5,
        rolling_window: int = 63,
        periods_per_year: float = 252.0,
    ) -> dict[str, object]: ...
    def plot(
        self,
        *,
        benchmark: BacktestResult | None = None,
        title: str | None = None,
        interactive: bool = False,
        save: str | PathLike[str] | None = None,
        width: int = 1200,
        height: int = 760,
    ) -> Tearsheet: ...

class BacktestComparison(Mapping[str, BacktestResult]):
    """Side-by-side multi-strategy backtest comparison (read-only ``Mapping``) returned by ``lab.backtest_many(...)``."""
    def __init__(
        self,
        results: Mapping[str, Any] | None = None,
        *,
        benchmark: Any | None = None,
        benchmark_name: str = "Benchmark",
    ) -> None: ...
    def __getitem__(self, key: str) -> BacktestResult: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[BacktestResult]: ...
    def items(self) -> ItemsView[str, BacktestResult]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, BacktestResult]: ...
    @classmethod
    def from_results(
        cls,
        results: Mapping[str, Any],
        *,
        benchmark: Any | None = None,
        benchmark_name: str = "benchmark",
    ) -> BacktestComparison: ...
    @property
    def benchmark(self) -> BacktestResult | None: ...
    @property
    def benchmark_name(self) -> str: ...
    def summary_table(
        self,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        benchmark: BacktestResult | None = None,
        n_trials: int | None = None,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        detail: Literal["compact", "pm"] = "compact",
        as_polars: bool = False,
    ) -> object: ...
    def pbo(
        self,
        *,
        n_subperiods: int = 16,
        max_combos: int = 2000,
        seed: int = 42,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        periods_per_year: float = 252.0,
        window: tuple[date | int | str, date | int | str] | None = None,
    ) -> dict[str, object]: ...
    def to_polars(
        self,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        benchmark: BacktestResult | None = None,
        n_trials: int | None = None,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        detail: Literal["compact", "pm"] = "compact",
    ) -> object: ...
    def to_pandas(
        self,
        *,
        window: tuple[date | int | str, date | int | str] | None = None,
        benchmark: BacktestResult | None = None,
        n_trials: int | None = None,
        rf: float | Sequence[float] | Mapping[date | int | str, float] | None = None,
        detail: Literal["compact", "pm"] = "compact",
    ) -> object: ...
    def plot(
        self,
        *,
        title: str | None = None,
        window: tuple[date | int | str, date | int | str] | None = None,
        interactive: bool = False,
        save: str | PathLike[str] | None = None,
        width: int = 1200,
        height: int = 760,
    ) -> Tearsheet: ...

class EpochView:
    def __init__(self, cutoff: str | None, generation: int) -> None: ...
    @property
    def cutoff(self) -> str | None: ...
    @property
    def generation(self) -> int: ...

class LinearSpec:
    def __init__(
        self,
        model: Literal[
            "ols",
            "ridge",
            "ridge_cv",
            "lasso",
            "lasso_cv",
            "elastic_net",
            "elastic_net_cv",
            "equal_weight",
        ] = "lasso_cv",
        label: str | None = "cs_rank_gauss(fwd_ret(vwap, 5))",
        mask: str | None = None,
        cadence_days: int = 20,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        alpha: float | None = None,
        alphas: tuple[float, ...] | None = None,
        l1_ratio: float = 0.5,
        cv_folds: int = 5,
        positive: bool = False,
        fit_intercept: bool = False,
        l1_normalize: bool = False,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "cs_rank",
        impute: Literal["zero", "median", "drop"] = "zero",
        post_zscore: bool = False,
        features: tuple[str, ...] | None = None,
        weights: Mapping[str, float] | Sequence[float] | None = None,
        min_feature_weight: float | None = None,
        max_feature_weight: float | None = None,
        role: Literal["feature", "alpha_score", "direct_weights"] = "alpha_score",
    ) -> None: ...
    @property
    def model(self) -> str: ...
    @property
    def label(self) -> str | None: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def cadence_days(self) -> int: ...
    @property
    def fit_mode(self) -> str: ...
    @property
    def rolling_window_days(self) -> int | None: ...
    @property
    def purge_gap(self) -> int | None: ...
    @property
    def alpha(self) -> float | None: ...
    @property
    def alphas(self) -> tuple[float, ...] | None: ...
    @property
    def l1_ratio(self) -> float: ...
    @property
    def cv_folds(self) -> int: ...
    @property
    def positive(self) -> bool: ...
    @property
    def fit_intercept(self) -> bool: ...
    @property
    def l1_normalize(self) -> bool: ...
    @property
    def feature_transform(self) -> str: ...
    @property
    def impute(self) -> str: ...
    @property
    def post_zscore(self) -> bool: ...
    @property
    def features(self) -> tuple[str, ...] | None: ...
    @property
    def weights(self) -> dict[str, float] | None: ...
    @property
    def min_feature_weight(self) -> float | None: ...
    @property
    def max_feature_weight(self) -> float | None: ...
    @property
    def role(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LinearSpec: ...

class LgbmSpec:
    def __init__(
        self,
        label: str | None = None,
        mask: str | None = None,
        cadence_days: int = 20,
        n_estimators: int = 64,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        lgbm_params: Mapping[str, object] | None = None,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "none",
        post_zscore: bool = False,
        include_model_text: bool = False,
        features: tuple[str, ...] | None = None,
        monotone_constraints: Mapping[str, int] | Sequence[int] | None = None,
        refit_cadence: str | None = None,
        sample_weight_expr: str | None = None,
        eval_frac: float | None = None,
        early_stopping_rounds: int | None = None,
        train_stride: int = 1,
        ndcg_truncation: int | None = None,
        role: Literal["feature", "alpha_score", "direct_weights"] = "alpha_score",
    ) -> None: ...
    @property
    def label(self) -> str | None: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def cadence_days(self) -> int: ...
    @property
    def n_estimators(self) -> int: ...
    @property
    def fit_mode(self) -> str: ...
    @property
    def rolling_window_days(self) -> int | None: ...
    @property
    def purge_gap(self) -> int | None: ...
    @property
    def lgbm_params(self) -> Mapping[str, object] | None: ...
    @property
    def feature_transform(self) -> str: ...
    @property
    def post_zscore(self) -> bool: ...
    @property
    def include_model_text(self) -> bool: ...
    @property
    def features(self) -> tuple[str, ...] | None: ...
    @property
    def monotone_constraints(self) -> dict[str, int] | list[int] | None: ...
    @property
    def refit_cadence(self) -> str | None: ...
    @property
    def sample_weight_expr(self) -> str | None: ...
    @property
    def eval_frac(self) -> float | None: ...
    @property
    def early_stopping_rounds(self) -> int | None: ...
    @property
    def train_stride(self) -> int: ...
    @property
    def ndcg_truncation(self) -> int | None: ...
    @property
    def role(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LgbmSpec: ...

class OnlineExpertSpec:
    def __init__(
        self,
        method: Literal["fixed_share", "discounted_mwu"] = "fixed_share",
        eta: float = 1.0,
        alpha_share: float = 0.05,
        discount: float = 0.98,
        loss: Literal["rank_ic"] = "rank_ic",
        label: str | None = None,
        mask: str | None = None,
        purge_gap: int | None = None,
        min_obs: int = 5,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "none",
        post_zscore: bool = False,
        features: Sequence[str] | None = None,
        role: Literal["feature", "alpha_score", "direct_weights"] = "alpha_score",
    ) -> None: ...
    @property
    def method(self) -> str: ...
    @property
    def eta(self) -> float: ...
    @property
    def alpha_share(self) -> float: ...
    @property
    def discount(self) -> float: ...
    @property
    def loss(self) -> str: ...
    @property
    def label(self) -> str | None: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def purge_gap(self) -> int | None: ...
    @property
    def min_obs(self) -> int: ...
    @property
    def feature_transform(self) -> str: ...
    @property
    def post_zscore(self) -> bool: ...
    @property
    def features(self) -> tuple[str, ...] | None: ...
    @property
    def role(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> OnlineExpertSpec: ...

class NeuralSpec:
    def __init__(
        self,
        *,
        model_kind: Literal["conditioned_mlp", "causal_conv_transformer"] = "conditioned_mlp",
        projection: Literal["none", "intercept_only", "basis_matrix"] = "none",
        basis_exprs: Sequence[str] | None = None,
        macro_exprs: Sequence[str] | None = None,
        loss: str | Mapping[str, object] | None = None,
        hidden_dims: Sequence[int] | None = None,
        macro_lstm_hidden: int = 0,
        d_model: int = 16,
        n_heads: int = 2,
        conv_kernel: int = 3,
        seq_len: int = 8,
        dropout: float = 0.0,
        epochs: int = 20,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seeds: Sequence[int] | None = None,
        grad_clip_norm: float | None = 1.0,
        label: str | None = None,
        mask: str | None = None,
        cadence_days: int = 20,
        refit_cadence: str | None = None,
        fit_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window_days: int | None = None,
        purge_gap: int | None = None,
        feature_transform: Literal["none", "cs_rank", "cs_zscore", "cs_rank_gauss"] = "cs_rank",
        post_zscore: bool = False,
        features: Sequence[str] | None = None,
        role: Literal["feature", "alpha_score", "direct_weights"] = "alpha_score",
    ) -> None: ...
    @property
    def model_kind(self) -> str: ...
    @property
    def projection(self) -> str: ...
    @property
    def basis_exprs(self) -> tuple[str, ...]: ...
    @property
    def macro_exprs(self) -> tuple[str, ...]: ...
    @property
    def loss(self) -> dict[str, Any]: ...
    @property
    def hidden_dims(self) -> tuple[int, ...]: ...
    @property
    def macro_lstm_hidden(self) -> int: ...
    @property
    def d_model(self) -> int: ...
    @property
    def n_heads(self) -> int: ...
    @property
    def conv_kernel(self) -> int: ...
    @property
    def seq_len(self) -> int: ...
    @property
    def dropout(self) -> float: ...
    @property
    def epochs(self) -> int: ...
    @property
    def lr(self) -> float: ...
    @property
    def weight_decay(self) -> float: ...
    @property
    def seeds(self) -> tuple[int, ...]: ...
    @property
    def grad_clip_norm(self) -> float | None: ...
    @property
    def label(self) -> str | None: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def cadence_days(self) -> int: ...
    @property
    def refit_cadence(self) -> str | None: ...
    @property
    def fit_mode(self) -> str: ...
    @property
    def rolling_window_days(self) -> int | None: ...
    @property
    def purge_gap(self) -> int | None: ...
    @property
    def feature_transform(self) -> str: ...
    @property
    def post_zscore(self) -> bool: ...
    @property
    def features(self) -> tuple[str, ...] | None: ...
    @property
    def role(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> NeuralSpec: ...

class DirectWeightsGuardrail:
    def __init__(
        self,
        *,
        max_abs_weight: float = 0.10,
        max_gross_exposure: float = 1.0,
        net_exposure_bounds: tuple[float, float] = (-1.0, 1.0),
        long_only: bool = False,
        zero_non_tradable: bool = True,
        renormalize_after_mask: bool = False,
    ) -> None: ...
    @property
    def max_abs_weight(self) -> float: ...
    @property
    def max_gross_exposure(self) -> float: ...
    @property
    def net_exposure_bounds(self) -> tuple[float, float]: ...
    @property
    def long_only(self) -> bool: ...
    @property
    def zero_non_tradable(self) -> bool: ...
    @property
    def renormalize_after_mask(self) -> bool: ...
    def project(
        self,
        raw_weights: NDArray[np.float64] | Sequence[Sequence[float]],
        tradable_mask: NDArray[np.bool_] | Sequence[Sequence[bool]],
    ) -> NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> DirectWeightsGuardrail: ...

class StratNeuralResearch:
    @property
    def dates(self) -> list[int]: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def factor_fingerprints(self) -> list[str]: ...
    @property
    def input_version_fingerprints(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def baseline(self) -> NDArray[np.float64]: ...
    @property
    def labels(self) -> NDArray[np.float64]: ...
    @property
    def missing(self) -> list[list[str | None]]: ...
    @property
    def label_missing(self) -> list[list[str | None]]: ...
    @property
    def label_input_version(self) -> dict[str, Any]: ...
    @property
    def parameters(self) -> dict[str, Any]: ...
    @property
    def windows(self) -> list[dict[str, Any]]: ...
    @property
    def estimated_allocation_bytes(self) -> int: ...
    def to_factor(self, name: str | None = None, *, include_fitted: bool = False) -> Factor: ...
    def to_polars(
        self, *, symbols: Sequence[str] | None = None, include_fitted: bool = False
    ) -> Any: ...
    def to_pandas(
        self, *, symbols: Sequence[str] | None = None, include_fitted: bool = False
    ) -> Any: ...

class OnlineExpertResult:
    @property
    def dates(self) -> list[int]: ...
    @property
    def date_strs(self) -> list[str]: ...
    @property
    def codes(self) -> list[str]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def expert_names(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def weights(self) -> NDArray[np.float64]: ...
    @property
    def n_eff(self) -> NDArray[np.float64]: ...
    @property
    def n_updates(self) -> int: ...
    @property
    def final_weights(self) -> dict[str, float]: ...
    @property
    def mean_n_eff(self) -> float: ...
    @property
    def min_n_eff(self) -> float: ...
    @property
    def weight_turnover(self) -> float: ...
    @property
    def summary(self) -> dict[str, Any]: ...
    def to_factor(self, name: str | None = None) -> Factor: ...

class BlendSpec:
    def __init__(
        self,
        method: Literal[
            "equal_weight", "rank_average", "zscore_average", "rank_gauss_average"
        ] = "rank_average",
        weights: Sequence[float] | Mapping[str, float] | None = None,
        mask: str | None = None,
        missing_policy: Literal["renormalize", "zero", "drop"] = "renormalize",
    ) -> None: ...
    @property
    def method(self) -> str: ...
    @property
    def weights(self) -> Sequence[float] | Mapping[str, float] | None: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def missing_policy(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> BlendSpec: ...

class Pipeline:
    """Declarative end-to-end research & pseudo-prod pipeline.

    ``factors`` may be omitted (``None``) or empty (``{}``) when ``models=None``
    and ``optimizer`` uses an alpha-free risk solver (``solver="erc"`` or
    ``solver="risk_budget"``).
    """
    def __init__(
        self,
        *,
        factors: Mapping[str, str | Factor] | None = None,
        mask: str | None = None,
        universe: UniverseSpec | str | None = None,
        universes: Sequence[UniverseSpec] | None = None,
        learned_features: Mapping[str, LinearSpec | LgbmSpec | OnlineExpertSpec | NeuralSpec]
        | None = None,
        models: Mapping[str, LinearSpec | LgbmSpec | OnlineExpertSpec | NeuralSpec] | None = None,
        blend: BlendSpec | None = None,
        optimizer: BookSpec | None = None,
        direct_weights_guardrail: DirectWeightsGuardrail | None = None,
        execution: ExecutionSpec | None = None,
        name: str | None = None,
    ) -> None: ...
    @property
    def factors(self) -> dict[str, str]: ...
    @property
    def mask(self) -> str | None: ...
    @property
    def universes(self) -> tuple[UniverseSpec, ...]: ...
    @property
    def learned_features(
        self,
    ) -> dict[str, LinearSpec | LgbmSpec | OnlineExpertSpec | NeuralSpec] | None: ...
    @property
    def models(
        self,
    ) -> dict[str, LinearSpec | LgbmSpec | OnlineExpertSpec | NeuralSpec] | None: ...
    @property
    def blend(self) -> BlendSpec | None: ...
    @property
    def optimizer(self) -> BookSpec | None: ...
    @property
    def direct_weights_guardrail(self) -> DirectWeightsGuardrail | None: ...
    @property
    def execution(self) -> ExecutionSpec | None: ...
    @property
    def name(self) -> str | None: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    def to_json(self, *, indent: int | None = 2) -> str: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Pipeline: ...
    @classmethod
    def from_json(cls, payload: str) -> Pipeline: ...

class PipelineRun:
    @property
    def pipeline(self) -> Pipeline: ...
    @property
    def factors(self) -> dict[str, Factor]: ...
    @property
    def models(self) -> dict[str, object]: ...
    @property
    def signal(self) -> object: ...
    @property
    def opt(self) -> OptResult | None: ...
    @property
    def backtest(self) -> BacktestResult | None: ...
    def conversion_funnel(
        self,
        *,
        groups: int = 5,
        benchmark: Any | None = None,
        friction_mults: Sequence[float] = (0.0, 1.0, 2.0),
        as_polars: bool = True,
    ) -> Any: ...

class PipelineComparison:
    """Multi-pipeline batch execution and side-by-side comparison container."""
    @property
    def runs(self) -> dict[str, PipelineRun]: ...
    @property
    def comparison(self) -> BacktestComparison: ...
    def summary_table(
        self,
        *,
        detail: Literal["compact", "pm"] = "compact",
        n_trials: int | None = None,
        rf: float = 0.0,
        as_polars: bool = True,
    ) -> Any: ...
    def to_polars(
        self,
        *,
        detail: Literal["compact", "pm"] = "compact",
        n_trials: int | None = None,
        rf: float = 0.0,
    ) -> Any: ...
    def to_pandas(
        self,
        *,
        detail: Literal["compact", "pm"] = "compact",
        n_trials: int | None = None,
        rf: float = 0.0,
    ) -> Any: ...
    def pbo(
        self,
        *,
        n_subperiods: int = 16,
        max_combos: int = 4096,
        seed: int = 42,
        rf: float = 0.0,
    ) -> dict[str, Any]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: str) -> PipelineRun: ...
    def __contains__(self, key: str) -> bool: ...

class LivePrediction:
    """Type-isolated live next-session prediction (``lag_sessions == 0``).

    Rejected with ``LookaheadError`` if passed to historical backtest, quantile, or optimize APIs.
    """
    @property
    def as_of_date(self) -> str: ...
    @property
    def for_execution_session(self) -> str: ...
    @property
    def lag_sessions(self) -> int: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def instruments(self) -> list[int]: ...
    @property
    def signal(self) -> NDArray[np.float64]: ...
    @property
    def target_weights(self) -> NDArray[np.float64] | None: ...
    @property
    def solver_status(self) -> str | None: ...
    @property
    def is_rebalance_day(self) -> bool | None: ...
    @property
    def ref_prices(self) -> NDArray[np.float64] | None: ...
    @property
    def universe_flags(self) -> dict[str, NDArray[np.bool_]]: ...
    @property
    def max_weight_caps(self) -> NDArray[np.float64] | None: ...
    @property
    def factor_values(self) -> dict[str, NDArray[np.float64]]: ...
    @property
    def model_scores(self) -> dict[str, NDArray[np.float64]]: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_dict(self) -> dict[str, object]: ...

class PseudoProdResult:
    """Chronological day-by-day pseudo-production replay result."""
    @property
    def dates(self) -> list[str]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def matching(self) -> str: ...
    @property
    def initial_cash(self) -> float: ...
    @property
    def nav(self) -> NDArray[np.float64]: ...
    @property
    def daily_returns(self) -> NDArray[np.float64]: ...
    @property
    def cash(self) -> NDArray[np.float64]: ...
    @property
    def cash_ratio(self) -> NDArray[np.float64]: ...
    @property
    def turnover_1way(self) -> NDArray[np.float64]: ...
    @property
    def realized_weights(self) -> NDArray[np.float64]: ...
    @property
    def target_weights(self) -> NDArray[np.float64]: ...
    @property
    def signals(self) -> NDArray[np.float64]: ...
    @property
    def solver_statuses(self) -> list[str]: ...
    @property
    def summary(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any:
        """Convert daily trajectory to ``polars.DataFrame``.

        Columns: ``trade_date``, ``nav``, ``daily_return``, ``return`` (alias of ``daily_return``),
        ``cash``, ``cash_ratio``, ``turnover_1way`` (``0.5 * sum |Δw|``), ``turnover_2way``
        (``2.0 * turnover_1way``), and ``solver_status``.
        """
    def to_pandas(self) -> Any:
        """Convert daily trajectory to ``pandas.DataFrame`` with the exact same columns as ``to_polars()``."""
    def compare_matrix(
        self,
        matrix_run: PipelineRun | Mapping[str, Any],
        *,
        signal_tol: float = 1e-6,
        weight_tol: float = 1e-3,
        tracking_error_tol: float = 0.05,
    ) -> dict[str, Any]: ...

class TruncationAuditReport:
    """Multi-date physical future-truncation zero-lookahead certification report (``AF-100``)."""
    @property
    def passed(self) -> bool: ...
    @property
    def max_abs_diff(self) -> float: ...
    @property
    def tol(self) -> float: ...
    @property
    def per_date(self) -> list[dict[str, object]]: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def universe_mismatch_cells(self) -> int: ...
    @property
    def elapsed_ms(self) -> float: ...
    @property
    def per_key_max_diff(self) -> dict[str, float]: ...
    @property
    def first_violation(self) -> dict[str, Any] | None: ...
    def summary_table(self, *, as_polars: bool = False) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...

class UniverseSpec:
    """Named declarative point-in-time (PIT) universe predicate.

    Constructed as ``UniverseSpec(name, expr, parent=None, description=None)`` where ``expr``
    is a causal DSL boolean/numeric predicate and optional ``parent`` intersects with a parent
    universe via logical AND. Registered names resolve directly as causal ``1.0 / 0.0`` predicates
    in expressions and ``BookSpec``.
    """
    def __init__(
        self,
        name: str,
        expr: str,
        parent: str | None = None,
        description: str | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def expr(self) -> str: ...
    @property
    def parent(self) -> str | None: ...
    @property
    def description(self) -> str | None: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    def to_json(self, *, indent: int | None = 2) -> str: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> UniverseSpec: ...
    @classmethod
    def from_json(cls, payload: str) -> UniverseSpec: ...

class SessionClock:
    """Exchange intraday session clock controlling lunch-break resets and cross-midnight ``trading_day`` rollover.

    Presets:
    - ``"cn_equity"``: China A-share & convertible bond sessions (``09:30-11:30``, ``13:00-15:00``).
    - ``"cn_futures"``: China futures with night-session rollover (``>=20:00`` local time attributed
      to the next trading day ``T+1``, ``night_rollover_sec=72000``).
    - ``"utc_24x7"``: Continuous 24/7 UTC session clock.
    - ``"custom"``: User-defined ``sessions=[(start_sec, end_sec), ...]`` and optional ``night_rollover_sec``.
    """
    def __init__(
        self,
        name: Literal["cn_equity", "cn_futures", "utc_24x7", "custom"] = "cn_equity",
        *,
        sessions: Sequence[tuple[int, int]] | None = None,
        night_rollover_sec: int | None = None,
    ) -> None: ...
    @classmethod
    def cn_equity(cls) -> SessionClock: ...
    @classmethod
    def cn_futures(cls) -> SessionClock: ...
    @classmethod
    def utc_24x7(cls) -> SessionClock: ...
    @property
    def name(self) -> Literal["cn_equity", "cn_futures", "utc_24x7", "custom"]: ...
    @property
    def night_rollover_sec(self) -> int | None: ...
    def to_dict(self) -> str | dict[str, object]: ...

class TableSource:
    """Declarative primary or sidecar tabular market data source for ``DataSpec`` and intraday matching.

    Accepts Parquet files, Hive trees, explicit file lists/globs, in-memory DataFrames
    (Polars/PyArrow/DuckDB/Pandas via Arrow PyCapsule), or read-only ClickHouse tables via
    ``TableSource.from_clickhouse(...)``. Supports intraday metadata via ``frequency``,
    ``timestamp_col``, and ``session_clock``.
    """
    def __init__(
        self,
        path: str | PathLike[str] | Sequence[str | PathLike[str]] | object,
        key: str = "ts_code",
        date_col: str = "trade_date",
        partition_keys: tuple[str, ...] | Sequence[str] | None = None,
        glob: str | None = None,
        frequency: Literal["1d", "1h", "8h", "30m", "15m", "5m", "1m", "tick"] | None = None,
        timestamp_col: str | None = None,
        session_clock: SessionClock | str | None = None,
    ) -> None: ...
    @property
    def path(self) -> str | PathLike[str] | object: ...
    @property
    def key(self) -> str: ...
    @property
    def date_col(self) -> str: ...
    @property
    def partition_keys(self) -> tuple[str, ...] | None: ...
    @property
    def glob(self) -> str | None: ...
    @property
    def frequency(self) -> Literal["1d", "1h", "8h", "30m", "15m", "5m", "1m", "tick"] | None: ...
    @property
    def timestamp_col(self) -> str | None: ...
    @property
    def session_clock(self) -> SessionClock | None: ...
    @classmethod
    def from_clickhouse(
        cls,
        table: str,
        *,
        date_col: str = "trade_date",
        symbol_col: str | None = "ts_code",
        columns: Sequence[str] | None = None,
        where: str | None = None,
        final_: bool = False,
        dedup_order_by: str | None = None,
        date_format: Literal["auto", "date", "ymd_int", "ymd_str", "ymd_iso", "datetime"] = "auto",
        cache_dir: str | PathLike[str] | None = None,
        url_env: str = "ALFARS_CH_URL",
        user_env: str = "ALFARS_CH_USER",
        password_env: str = "ALFARS_CH_PASSWORD",
        database_env: str = "ALFARS_CH_DATABASE",
        timeout_secs: int = 120,
        max_rows: int | None = None,
        date_tz: str = "UTC",
        key_col: str | None = None,
        key: str | None = None,
        name: str | None = None,
        frequency: Literal["1d", "1h", "8h", "30m", "15m", "5m", "1m", "tick"] | None = None,
        timestamp_col: str | None = None,
        session_clock: SessionClock | str | None = None,
    ) -> TableSource:
        """Construct a declarative, read-only ClickHouse ``TableSource``.

        Enforces ``readonly=1`` on every HTTP query, validates identifiers and optional row-level
        ``where`` predicates against a strict read-only safe subset (zero raw SQL), resolves URL
        and credentials strictly from environment variables, and supports partition-pruning-safe
        ``date_format`` modes (``"auto"``, ``"date"``, ``"ymd_int"``, ``"ymd_str"``, ``"ymd_iso"``,
        ``"datetime"``).
        """
    def to_dict(self) -> dict[str, object]: ...

class TableJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        on: tuple[str, ...] | Sequence[str] = ("ts_code", "trade_date"),
        fields: Sequence[str] | Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        filter: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def on(self) -> tuple[str, ...]: ...
    @property
    def fields(self) -> Sequence[str] | Mapping[str, str] | None: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class StaticJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        on: str = "ts_code",
        fields: Sequence[str] | Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        filter: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def on(self) -> str: ...
    @property
    def fields(self) -> Sequence[str] | Mapping[str, str] | None: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class AsofJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        by: str | tuple[str, str] | None = None,
        event_date: str = "ann_date",
        fields: Sequence[str] | Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        filter: str | None = None,
        freshness_days: int | None = None,
        map_non_trading_to: str | None = None,
        order_by: str | Sequence[str] | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        strict_after: bool = False,
        date_offset_days: int = 0,
        vintage_date: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def by(self) -> str: ...
    @property
    def left_on(self) -> str | None: ...
    @property
    def right_on(self) -> str | None: ...
    @property
    def event_date(self) -> str: ...
    @property
    def fields(self) -> Sequence[str] | Mapping[str, str] | None: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def freshness_days(self) -> int | None: ...
    @property
    def map_non_trading_to(self) -> str | None: ...
    @property
    def order_by(self) -> tuple[str, ...] | None: ...
    @property
    def strict_after(self) -> bool: ...
    @property
    def date_offset_days(self) -> int: ...
    @property
    def vintage_date(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class EventTriggerJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        by: str | tuple[str, str] | None = None,
        event_date: str = "ann_date",
        predicate: str | None = None,
        alias: str = "triggered",
        mode: str = "ever_triggered",
        filter: str | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def by(self) -> str: ...
    @property
    def left_on(self) -> str | None: ...
    @property
    def right_on(self) -> str | None: ...
    @property
    def event_date(self) -> str: ...
    @property
    def predicate(self) -> str | None: ...
    @property
    def alias(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class EventCountJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        by: str | tuple[str, str] | None = None,
        date_col: str = "trade_date",
        predicate: str | None = None,
        window_td: int = 20,
        alias: str = "event_count",
        filter: str | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def by(self) -> str: ...
    @property
    def left_on(self) -> str | None: ...
    @property
    def right_on(self) -> str | None: ...
    @property
    def date_col(self) -> str: ...
    @property
    def predicate(self) -> str | None: ...
    @property
    def window_td(self) -> int: ...
    @property
    def alias(self) -> str: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class EventAggJoin:
    """PIT-causal rolling, cumulative, or dual-date event-table aggregation join."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        by: str | tuple[str, str] | None = None,
        event_date: str = "ann_date",
        window_days: int | None = None,
        aggs: Mapping[str, str | tuple[str, str]] | None = None,
        filter: str | None = None,
        freshness_days: int | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        dedup_by: str | Sequence[str] | None = None,
        order_by: str | Sequence[str] | None = None,
        target_date: str | None = None,
        target_window_days: tuple[int, int] | None = None,
        window_offset_days: tuple[int, int] | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def by(self) -> str: ...
    @property
    def left_on(self) -> str | None: ...
    @property
    def right_on(self) -> str | None: ...
    @property
    def event_date(self) -> str: ...
    @property
    def window_days(self) -> int | None: ...
    @property
    def window_offset_days(self) -> tuple[int, int] | None: ...
    @property
    def aggs(self) -> dict[str, object]: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def freshness_days(self) -> int | None: ...
    @property
    def dedup_by(self) -> tuple[str, ...] | None: ...
    @property
    def order_by(self) -> tuple[str, ...] | None: ...
    @property
    def target_date(self) -> str | None: ...
    @property
    def target_window_days(self) -> tuple[int, int] | None: ...
    def to_dict(self) -> dict[str, object]: ...

class IntervalJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        by: str | tuple[str, str] | None = None,
        start_date: str = "start_date",
        end_date: str = "end_date",
        predicate: str | None = None,
        alias: str = "in_interval",
        fields: Sequence[str] | Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        filter: str | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        ann_date: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def by(self) -> str: ...
    @property
    def left_on(self) -> str | None: ...
    @property
    def right_on(self) -> str | None: ...
    @property
    def start_date(self) -> str: ...
    @property
    def end_date(self) -> str: ...
    @property
    def ann_date(self) -> str | None: ...
    @property
    def predicate(self) -> str | None: ...
    @property
    def alias(self) -> str: ...
    @property
    def fields(self) -> Sequence[str] | Mapping[str, str] | None: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class DateAsofJoin:
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        event_date: str = "trade_date",
        fields: Sequence[str] | Mapping[str, str] | None = None,
        aliases: Mapping[str, str] | None = None,
        filter: str | None = None,
        freshness_days: int | None = None,
        order_by: str | Sequence[str] | None = None,
        strict_after: bool = False,
        date_offset_days: int = 0,
        vintage_date: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def event_date(self) -> str: ...
    @property
    def fields(self) -> Sequence[str] | Mapping[str, str] | None: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def freshness_days(self) -> int | None: ...
    @property
    def order_by(self) -> tuple[str, ...] | None: ...
    @property
    def strict_after(self) -> bool: ...
    @property
    def date_offset_days(self) -> int: ...
    @property
    def vintage_date(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class FundamentalAsofJoin:
    """Schema-agnostic PIT quarterly fundamental join with restatement gating, YTD->SingleQ/TTM differencing, and quarter lags."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        *,
        by: str | tuple[str, str] | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        ann_date: str = "ann_date",
        f_ann_date: str | None = "f_ann_date",
        update_flag: str | None = "update_flag",
        period_end: str = "end_date",
        valid_period_mmdd: Sequence[str] | None = None,
        dedup_mode: str = "first_filing",
        enforce_monotonic_period: bool = True,
        map_non_trading_to: str | None = "next_open",
        ytd_flow_fields: Sequence[str] | Mapping[str, str] | None = None,
        stock_fields: Sequence[str] | Mapping[str, str] | None = None,
        quarter_lags: Mapping[str, Sequence[int]] | None = None,
        expose_period_index: str | None = None,
        filter: str | None = None,
        freshness_days: int | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def left_key(self) -> str: ...
    @property
    def right_key(self) -> str: ...
    @property
    def ann_date(self) -> str: ...
    @property
    def f_ann_date(self) -> str | None: ...
    @property
    def update_flag(self) -> str | None: ...
    @property
    def period_end(self) -> str: ...
    @property
    def valid_period_mmdd(self) -> tuple[str, ...]: ...
    @property
    def dedup_mode(self) -> str: ...
    @property
    def enforce_monotonic_period(self) -> bool: ...
    @property
    def map_non_trading_to(self) -> str | None: ...
    @property
    def ytd_flow_fields(self) -> dict[str, str]: ...
    @property
    def stock_fields(self) -> dict[str, str]: ...
    @property
    def quarter_lags(self) -> dict[str, tuple[int, ...]]: ...
    @property
    def expose_period_index(self) -> str | None: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def freshness_days(self) -> int | None: ...
    def to_dict(self) -> dict[str, object]: ...

class EventStateJoin:
    """PIT event-driven state machine or subkey-tracked active-position aggregator."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        *,
        by: str | tuple[str, str] | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        event_date: str = "ann_date",
        transitions: Sequence[tuple[str, float, int]] | None = None,
        alias: str = "event_state",
        initial_state: float = 0.0,
        ttl_days: int | None = None,
        expiry_date_col: str | None = None,
        subkey: str | None = None,
        subkey_value_col: str | None = None,
        subkey_agg: str | None = None,
        filter: str | None = None,
        map_non_trading_to: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def left_key(self) -> str: ...
    @property
    def right_key(self) -> str: ...
    @property
    def event_date(self) -> str: ...
    @property
    def transitions(self) -> tuple[tuple[str, float, int], ...]: ...
    @property
    def alias(self) -> str: ...
    @property
    def initial_state(self) -> float: ...
    @property
    def ttl_days(self) -> int | None: ...
    @property
    def expiry_date_col(self) -> str | None: ...
    @property
    def subkey(self) -> str | None: ...
    @property
    def subkey_value_col(self) -> str | None: ...
    @property
    def subkey_agg(self) -> str | None: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def map_non_trading_to(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class IntradayRollupJoin:
    """Declarative sub-daily bar-to-daily rollup join with completed-session microstructure operators and cross-midnight session clock pruning."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        *,
        by: str | tuple[str, str] | None = "ts_code",
        left_on: str | None = None,
        right_on: str | None = None,
        bar_derived: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        aggs: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        bar_cutoff_time: str | None = None,
        filter: str | None = None,
        session_clock: SessionClock | str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def left_key(self) -> str: ...
    @property
    def right_key(self) -> str: ...
    @property
    def bar_derived(self) -> tuple[tuple[str, str], ...]: ...
    @property
    def aggs(self) -> dict[str, str]: ...
    @property
    def bar_cutoff_time(self) -> str | None: ...
    @property
    def filter(self) -> str | None: ...
    @property
    def session_clock(self) -> SessionClock | None: ...
    def to_dict(self) -> dict[str, object]: ...

class FuturesRollJoin:
    """Strictly causal futures continuous-contract and term-structure join."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        *,
        product_col: str = "fut_code",
        contract_col: str = "ts_code",
        expiry_col: str | None = None,
        rank_by: str = "oi",
        decision_lag_td: int = 1,
        monotonic_forward: bool = True,
        confirm_days: int = 1,
        slots: Sequence[str] | None = ("dominant", "near", "next", "far"),
        fields: Sequence[str] | None = (
            "open",
            "high",
            "low",
            "close",
            "settle",
            "vol",
            "oi",
            "amount",
        ),
        compute_roll_adjusted_ret: bool = True,
        filter: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def product_col(self) -> str: ...
    @property
    def contract_col(self) -> str: ...
    @property
    def expiry_col(self) -> str | None: ...
    @property
    def rank_by(self) -> str: ...
    @property
    def decision_lag_td(self) -> int: ...
    @property
    def monotonic_forward(self) -> bool: ...
    @property
    def confirm_days(self) -> int: ...
    @property
    def slots(self) -> tuple[str, ...]: ...
    @property
    def fields(self) -> tuple[str, ...]: ...
    @property
    def compute_roll_adjusted_ret(self) -> bool: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class OptionSurfaceJoin:
    """Strictly single-date option chain to underlying volatility-surface join."""
    def __init__(
        self,
        source: str | PathLike[str] | TableSource | object,
        *,
        underlying_col: str = "underlying",
        contract_col: str = "ts_code",
        call_put_col: str = "call_put",
        strike_col: str = "exercise_price",
        expiry_col: str = "maturity_date",
        price_col: str = "close",
        spot_col: str | None = None,
        vol_col: str = "vol",
        oi_col: str = "oi",
        multiplier_col: str | None = "per_unit",
        multiplier_policy: str = "dominant_oi",
        min_dte: int = 7,
        target_tenors_days: Sequence[int] | None = (30, 60),
        metrics: Sequence[str] | None = (
            "atm_iv",
            "rr25",
            "bf25",
            "term_slope",
            "pc_vol_ratio",
            "pc_oi_ratio",
        ),
        rf_field: str = "rf",
        div_yield_field: str | None = None,
        filter: str | None = None,
    ) -> None: ...
    @property
    def source(self) -> object: ...
    @property
    def underlying_col(self) -> str: ...
    @property
    def contract_col(self) -> str: ...
    @property
    def call_put_col(self) -> str: ...
    @property
    def strike_col(self) -> str: ...
    @property
    def expiry_col(self) -> str | None: ...
    @property
    def price_col(self) -> str: ...
    @property
    def spot_col(self) -> str | None: ...
    @property
    def vol_col(self) -> str: ...
    @property
    def oi_col(self) -> str: ...
    @property
    def multiplier_col(self) -> str | None: ...
    @property
    def multiplier_policy(self) -> str: ...
    @property
    def min_dte(self) -> int: ...
    @property
    def target_tenors_days(self) -> tuple[int, ...]: ...
    @property
    def metrics(self) -> tuple[str, ...]: ...
    @property
    def rf_field(self) -> str: ...
    @property
    def div_yield_field(self) -> str | None: ...
    @property
    def filter(self) -> str | None: ...
    def to_dict(self) -> dict[str, object]: ...

class FactorCorrMatrix:
    """Cross-sectional pairwise factor correlation matrix returned by ``lab.factor.corr_matrix``."""
    @property
    def names(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def valid_days(self) -> NDArray[np.int64]: ...
    @property
    def method(self) -> str: ...
    @property
    def max_abs_offdiag(self) -> float: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_dict(self) -> dict[str, object]: ...

class TrialLedgerConfig:
    """Configuration for opt-in cross-session asset-scoped 3-ledger trial governance."""
    def __init__(
        self,
        store_dir: str | PathLike[str] | None = None,
        *,
        mode: Literal["off", "readonly", "record"] = "off",
        asset_class: str = "default",
        is_val_max_date: Any | None = None,
    ) -> None: ...
    @property
    def store_dir(self) -> str: ...
    @property
    def mode(self) -> Literal["off", "readonly", "record"]: ...
    @property
    def asset_class(self) -> str: ...
    @property
    def is_val_max_date(self) -> str | None: ...

class FactorLedgerReport(Mapping[str, Any]):
    """Typed Factor Ledger query report (read-only ``Mapping``)."""
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[Any]: ...
    def items(self) -> ItemsView[str, Any]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def summary_table(self, *, as_polars: bool = True) -> Any: ...

class StrategyLedgerReport(Mapping[str, Any]):
    """Typed Strategy Ledger query report (read-only ``Mapping``)."""
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[Any]: ...
    def items(self) -> ItemsView[str, Any]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def summary_table(self, *, as_polars: bool = True) -> Any: ...

class FactorBoardServer:
    """Running handle to the local read-only interactive Factor Board HTTP server."""
    @property
    def url(self) -> str: ...
    @property
    def host(self) -> str: ...
    @property
    def port(self) -> int: ...
    @property
    def store_dir(self) -> str: ...
    @property
    def is_running(self) -> bool: ...
    def stop(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: object,
        _exc_val: object,
        _exc_tb: object,
    ) -> bool: ...

class FactorWarehouse:
    """Standalone read-only handle to a persisted declarative FactorWarehouse."""
    @classmethod
    def open_readonly(
        cls,
        store_dir: str | PathLike[str] | None = None,
        *,
        asset_class: str = "default",
    ) -> FactorWarehouse: ...
    @classmethod
    def list_asset_classes(
        cls,
        store_dir: str | PathLike[str] | None = None,
    ) -> list[str]: ...
    @classmethod
    def serve(
        cls,
        store_dir: str | PathLike[str] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        asset_class: str | None = None,
        open_browser: bool = False,
        background: bool = False,
    ) -> FactorBoardServer: ...
    @property
    def store_dir(self) -> str: ...
    @property
    def asset_class(self) -> str: ...
    @property
    def read_only(self) -> bool: ...
    def list(
        self,
        status: Literal[
            "registered",
            "rejected",
            "invalidated",
            "retired",
            "sandbox",
            "candidate",
            "any",
        ]
        | None = "registered",
        freshness: Literal["valid", "due", "invalid", "any"] | None = None,
        family_id: str | None = None,
        tags: list[str] | None = None,
        role: Literal["alpha", "context"] | None = None,
        pillar: str | None = None,
        search: str | None = None,
        after_release_id: str | None = None,
        limit: int = 100,
    ) -> DeclarativeFactorPage: ...
    def get(self, release_id: str) -> DeclarativeFactorRecord: ...
    def history(
        self,
        release_id: str,
        after_event_id: str | None = None,
        limit: int = 100,
    ) -> DeclarativeFactorHistory: ...
    def aliases(
        self,
        release_id: str,
        after_candidate_id: str | None = None,
        limit: int = 100,
    ) -> list[FactorCandidate]: ...
    def summary(self) -> dict[str, Any]: ...
    def corr_matrix(
        self,
        *,
        role: Literal["alpha", "context"] | None = "alpha",
        status: str = "registered",
    ) -> FactorCorrMatrix | None: ...
    def export_catalog(
        self,
        format: Literal["markdown", "md", "html"] = "markdown",
        *,
        status: Literal[
            "registered",
            "rejected",
            "invalidated",
            "retired",
            "sandbox",
            "candidate",
            "any",
        ] = "registered",
        freshness: Literal["valid", "due", "invalid", "any"] = "valid",
        family_id: str | None = None,
        tags: list[str] | None = None,
        role: Literal["alpha", "context"] | None = None,
        pillar: str | None = None,
        search: str | None = None,
        title: str | None = None,
    ) -> str: ...
    def reload(self) -> bool: ...

class FactorWarehouseConfig:
    """Configuration for declarative, asset-agnostic FactorWarehouse binding."""
    def __init__(
        self,
        store_dir: str | PathLike[str] | None = None,
        *,
        asset_class: str = "default",
        is_val_max_date: date | int | str | None = None,
        fdr_method: str = "bh",
        fdr_alpha: float = 0.05,
        minimum_effect: float = 0.02,
        desired_power: float = 0.80,
        min_monotonicity: float = 0.50,
        min_coverage: float = 0.50,
        min_finite_ratio: float = 0.80,
        require_truncation_audit: bool = True,
        actor: str = "researcher",
        family: str = "default",
        groups: int = 5,
        ic_horizon: int = 5,
        ic_horizons: Sequence[int] | None = None,
        execution: str = "open",
    ) -> None: ...
    @property
    def store_dir(self) -> str: ...
    @property
    def asset_class(self) -> str: ...
    @property
    def is_val_max_date(self) -> str | None: ...
    @property
    def fdr_method(self) -> str: ...
    @property
    def fdr_alpha(self) -> float: ...
    @property
    def minimum_effect(self) -> float: ...
    @property
    def desired_power(self) -> float: ...
    @property
    def min_monotonicity(self) -> float: ...
    @property
    def min_coverage(self) -> float: ...
    @property
    def min_finite_ratio(self) -> float: ...
    @property
    def require_truncation_audit(self) -> bool: ...
    @property
    def actor(self) -> str: ...
    @property
    def family(self) -> str: ...
    @property
    def groups(self) -> int: ...
    @property
    def ic_horizon(self) -> int: ...
    @property
    def ic_horizons(self) -> list[int]: ...
    @property
    def execution(self) -> str: ...

class DeclarativeFactorRecord:
    """Declarative factor warehouse record with tiered role ('alpha' | 'context') and Train-only diagnostics."""
    @property
    def release_id(self) -> str: ...
    @property
    def definition_id(self) -> str: ...
    @property
    def display_name(self) -> str: ...
    @property
    def expression(self) -> str: ...
    @property
    def canonical_ast_hash(self) -> str: ...
    @property
    def universe(self) -> str: ...
    @property
    def direction(self) -> str: ...
    @property
    def role(self) -> Literal["alpha", "context"]: ...
    @property
    def asset_class(self) -> str: ...
    @property
    def alias_count(self) -> int: ...
    @property
    def tags(self) -> list[str]: ...
    @property
    def factor_id(self) -> int: ...
    @property
    def family_id(self) -> str: ...
    @property
    def policy_id(self) -> str: ...
    @property
    def cohort_id(self) -> str | None: ...
    @property
    def attempt_id(self) -> str | None: ...
    @property
    def warehouse_batch_id(self) -> str: ...
    @property
    def decision_event_id(self) -> str: ...
    @property
    def decision(self) -> str: ...
    @property
    def admission_rejections(self) -> list[str]: ...
    @property
    def lifecycle(self) -> Literal["sandbox", "candidate", "registered", "rejected", "invalidated", "retired"]: ...
    @property
    def freshness(self) -> Literal["valid", "due", "invalid"]: ...
    @property
    def disposition(self) -> str | None: ...
    @property
    def eval_window(self) -> tuple[str, str] | None: ...
    @property
    def mean_ic(self) -> float | None: ...
    @property
    def hac_t(self) -> float | None: ...
    @property
    def raw_p_value(self) -> float | None: ...
    @property
    def effective_p_value(self) -> float: ...
    @property
    def adjusted_q_value(self) -> float | None: ...
    @property
    def observed_effect(self) -> float | None: ...
    @property
    def minimum_effect(self) -> float: ...
    @property
    def meets_minimum_effect(self) -> bool: ...
    @property
    def monotonicity(self) -> float | None: ...
    @property
    def coverage(self) -> float | None: ...
    @property
    def finite_ratio(self) -> float | None: ...
    @property
    def truncation_max_diff(self) -> float | None: ...
    @property
    def paper_return_ann(self) -> float | None: ...
    @property
    def live_return_ann(self) -> float | None: ...
    @property
    def paper_vs_live_gap(self) -> float | None: ...
    @property
    def max_peer_corr(self) -> float | None: ...
    @property
    def power_status(self) -> Literal["adequate", "inadequate", "not_evaluated"] | None: ...
    @property
    def out_of_sample_verdict(self) -> Literal["fresh", "reused"] | None: ...
    @property
    def m_cum(self) -> int: ...
    @property
    def actor(self) -> str: ...
    @property
    def reason(self) -> str: ...
    @property
    def event_sequence(self) -> int: ...
    @property
    def at_micros(self) -> int: ...
    @property
    def is_current(self) -> bool: ...
    @property
    def pillar(self) -> str | None: ...
    @property
    def hypothesis(self) -> str | None: ...
    @property
    def ic_decay(self) -> dict[int, dict[str, float | int]] | None: ...
    @property
    def rank_autocorr(self) -> float | None: ...
    @property
    def yearly_ic(self) -> dict[str, dict[str, float | int]] | None: ...
    @property
    def quantile_profile(self) -> dict[str, Any] | None: ...
    @property
    def nearest_peers(self) -> list[dict[str, Any]]: ...
    @property
    def distribution_summary(self) -> dict[str, Any] | None: ...
    def to_dict(self) -> dict[str, object]: ...

class DeclarativeFactorPage:
    """Paginated declarative FactorWarehouse listing with Polars/Markdown/HTML export."""
    @property
    def records(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def next_after_release_id(self) -> str | None: ...
    @property
    def m_cum(self) -> int: ...
    @property
    def asset_class(self) -> str: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def summary_table(self, *, as_polars: bool = True) -> object: ...
    def to_markdown(self, *, include_graveyard: bool = True) -> str: ...
    def to_html(self, *, include_graveyard: bool = True) -> str: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> object: ...

class DeclarativeFactorHistory:
    """Decision history for a declarative factor release."""
    @property
    def release_id(self) -> str: ...
    @property
    def records(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def current(self) -> DeclarativeFactorRecord: ...
    @property
    def next_event_id(self) -> str | None: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def summary_table(self, *, as_polars: bool = True) -> object: ...
    def __len__(self) -> int: ...

class DeclarativeFactorBatchReport:
    """Batch admission / policy revision report for declarative FactorWarehouse."""
    @property
    def family_id(self) -> str: ...
    @property
    def policy_id(self) -> str: ...
    @property
    def trigger(self) -> Literal["cohort", "policy_revision"]: ...
    @property
    def cohort_id(self) -> str | None: ...
    @property
    def warehouse_batch_id(self) -> str: ...
    @property
    def eval_window(self) -> tuple[str, str] | None: ...
    @property
    def m_cum(self) -> int: ...
    @property
    def entries(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def accepted(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def rejected(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def due(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def aliases(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def lifecycle_updates(self) -> list[DeclarativeFactorRecord]: ...
    @property
    def decision_event_ids(self) -> list[str]: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def summary_table(self, *, as_polars: bool = True) -> object: ...
    def to_markdown(self, *, include_graveyard: bool = True) -> str: ...
    def to_html(self, *, include_graveyard: bool = True) -> str: ...

class ForeignAsset:
    def __init__(
        self,
        data: DataSpec,
        foreign_key: str = "stk_code",
        target_key: str = "ts_code",
        project_fields: Mapping[str, str] | None = None,
        project_universes: Sequence[str] | None = None,
        lookback_days: int | None = None,
    ) -> None: ...
    @property
    def data(self) -> DataSpec: ...
    @property
    def foreign_key(self) -> str: ...
    @property
    def target_key(self) -> str: ...
    @property
    def project_fields(self) -> Mapping[str, str] | None: ...
    @property
    def project_universes(self) -> Sequence[str] | None: ...
    @property
    def lookback_days(self) -> int | None: ...
    def to_dict(self) -> dict[str, object]: ...

class DataSpec:
    """Declarative multi-source PIT data assembly specification.

    Note on ``rename`` vs ``derived``: ``rename`` is applied at Stage-2 export (after joins and
    ``derived``/``post_derived``). Reference raw primary/join column names inside ``derived``
    (including unit conversions such as ``amount_yuan = "amount * 1000.0"``), and use ``rename``
    only to map final exported columns to canonical field names.
    """
    def __init__(
        self,
        primary: TableSource | str | PathLike[str] | object,
        calendar: TableSource | str | PathLike[str] | object | None = None,
        joins: Sequence[
            TableJoin
            | StaticJoin
            | AsofJoin
            | EventTriggerJoin
            | EventCountJoin
            | EventAggJoin
            | EventStateJoin
            | FundamentalAsofJoin
            | IntradayRollupJoin
            | FuturesRollJoin
            | OptionSurfaceJoin
            | IntervalJoin
            | DateAsofJoin
        ] = (),
        row_filter: str | None = None,
        derived: Mapping[str, str] | None = None,
        foreign_assets: Mapping[str, ForeignAsset] | None = None,
        universes: Sequence[UniverseSpec] = (),
        aliases: Mapping[str, str] | None = None,
        rename: Mapping[str, str] | None = None,
        symbols: Sequence[str] | None = None,
        custom_fields: Sequence[str] | None = None,
        allow_custom_fields: bool = True,
        post_derived: Mapping[str, str] | None = None,
        sanitize_adj_factor: Literal["ffill_or_one", "strict"] = "ffill_or_one",
    ) -> None: ...
    @property
    def primary(self) -> TableSource: ...
    @property
    def calendar(self) -> object: ...
    @property
    def joins(self) -> tuple[object, ...]: ...
    @property
    def row_filter(self) -> str | None: ...
    @property
    def derived(self) -> Mapping[str, str] | None: ...
    @property
    def foreign_assets(self) -> Mapping[str, ForeignAsset] | None: ...
    @property
    def universes(self) -> tuple[UniverseSpec, ...]: ...
    @property
    def aliases(self) -> Mapping[str, str] | None: ...
    @property
    def rename(self) -> Mapping[str, str] | None: ...
    @property
    def symbols(self) -> Sequence[str] | None: ...
    @property
    def custom_fields(self) -> Sequence[str] | None: ...
    @property
    def allow_custom_fields(self) -> bool: ...
    @property
    def post_derived(self) -> Mapping[str, str] | None: ...
    @property
    def sanitize_adj_factor(self) -> Literal["ffill_or_one", "strict"]: ...
    @property
    def fingerprint(self) -> str: ...
    def to_dict(self) -> dict[str, object]: ...
    def to_json(self, *, indent: int | None = 2) -> str: ...

def estimate_covariance(
    returns: object,
    method: Literal["ledoit_wolf", "diagonal", "sample", "ewma"] = "ledoit_wolf",
    min_obs: int = 2,
    halflife: float = 20.0,
    diag_shrink: float = 0.0,
) -> NDArray[np.float64]:
    """Estimate an `(N, N)` symmetric covariance matrix from a 2D `(T, N)` float64 return matrix.

    Supported methods:
    - ``"ledoit_wolf"``: pairwise-complete Ledoit-Wolf shrinkage toward scaled identity with PSD floor.
    - ``"ewma"``: causal pairwise-complete EWMA covariance with variance-preserving diagonal shrinkage and PSD floor.
    - ``"sample"``: complete-case unbiased sample covariance (``ddof=1``).
    - ``"diagonal"``: masked per-asset unbiased sample variance (``ddof=1``) expanded to a diagonal matrix.
    """

def solve_kkt(
    alpha: object,
    h_prev: object,
    lb: object,
    ub: object,
    *,
    gamma: float = 10.0,
    turnover_l1: float = 0.45,
    group_ids: object | None = None,
    max_group_weight: float | None = None,
    max_turnover_1way: float | None = None,
    min_pos_weight: float = 0.0,
    target_sum: float = 1.0,
) -> NDArray[np.float64]:
    """Solve a single cross-section exact KKT L1-turnover capped-simplex portfolio problem."""

def blend_sleeves(
    sleeves: Sequence[
        Sequence[tuple[date | datetime | int | str, Sequence[int], Sequence[float]]]
    ],
    *,
    allocation: Literal["equal"] | Sequence[float] = "equal",
    market_tz: str = "UTC",
    window: tuple[date | datetime | int | str, date | datetime | int | str] | None = None,
    max_rebalance_dates: int | None = None,
    max_assets: int | None = None,
    max_target_cells: int | None = None,
) -> dict[str, Any]:
    """Blend multiple chronological long-only sleeve books onto their sorted union instrument axis."""

def plan_portfolio_rebalance(
    cash: float,
    current_shares: object,
    target_weights: object,
    valuation_prices: object,
    *,
    exec_prices: object | None = None,
    fallback_prices: object | None = None,
    contract_multipliers: object | None = None,
    min_trade_delta: float = 0.0,
    lot_size: float | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
    max_position_values: object | None = None,
    min_trade_notional: float = 0.0,
    allow_short: bool = False,
    allow_odd_lot_full_exit: bool = True,
) -> dict[str, Any]:
    """Plan a stateless dense portfolio rebalance (MTM -> deadzone -> sells-first order intents)."""

def evaluate_t1_nav(
    weights: object,
    exec_prices: object,
    close_prices: object,
    *,
    nav_mode: Literal["compound", "additive"] = "compound",
    capital: float = 1.0,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
) -> dict[str, Any]:
    """Evaluate stateless T+1 two-leg matrix NAV with suspension-freeze carry and sided costs.

    Returns a dictionary containing 1D float64 NumPy arrays ``ret`` (shape ``(T,)``),
    ``nav`` (shape ``(T + 1,)``, ``nav[0] == capital``), ``turnover`` (shape ``(T,)``,
    two-sided executed weight turnover), and ``freeze_events`` (list of span dicts).
    """

def simulate_nav_backtest(
    weights: object,
    exec_prices: object,
    close_prices: object,
    *,
    booksize: float = 1.0,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
    lot_size: int | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
    slippage_model: Literal["flat", "sqrt_impact"] = "flat",
    impact_bps: float = 0.0,
    adv_floor: float = 1e6,
    adv: object | None = None,
    min_trade_delta: float = 0.0,
    min_commission: float = 0.0,
    allow_short: bool = False,
    allow_cash: bool = True,
    sell_before_buy: bool = True,
    contract_multipliers: object | None = None,
    can_buy: object | None = None,
    can_sell: object | None = None,
    skip_rebalance: object | None = None,
    warmup_days: int = 0,
) -> dict[str, Any]:
    """Simulate a stateless compounding NAV account backtest directly via `run_nav_account_weights`.

    Returns a dictionary with keys ``nav``, ``ret``, ``pnl``, ``turnover``, ``cost``,
    ``cash_ratio``, ``realized_weights`` (2D ``(T, N)`` float64 array), and
    ``active_holdings`` (1D ``(T,)`` int64 array).
    """

def evaluate_rank_ic(
    factor: object,
    forward_returns: object,
    *,
    lag: int = 0,
    horizon: int = 1,
    oos_start: date | int | str | None = None,
    dates: Sequence[date | int | str] | None = None,
) -> dict[str, Any]:
    """Evaluate cross-sectional Spearman Rank IC, Newey-West/Bartlett HAC inference, and lag-1 rank autocorrelation.

    Accepts matching 2D ``(T, N)`` or 1D ``(N,)`` float64 NumPy arrays or nested sequences for
    ``factor`` and ``forward_returns``. Returns a dictionary with keys ``daily_ic``
    (1D ``(T,)`` float64 array), ``mean_ic``, ``std_ic``, ``icir``, ``ann_icir``, ``t_stat``,
    ``t_stat_hac``, ``hac_se``, ``hac_p_value``, ``hac_failure``, ``scored_days``, ``pos_rate``,
    ``rank_autocorr_lag1``, plus ``is_summary`` / ``oos_summary`` when ``oos_start`` and
    ``dates`` are provided.
    """

def evaluate_multiple_testing(
    *,
    pvalues: Sequence[float] | object | None = None,
    method: Literal["bh", "by"] = "bh",
    returns: Sequence[float] | object | None = None,
    n_trials: int = 1,
    sr_trials_std_ann: float | None = None,
    periods_per_year: float = 252.0,
    strategy_returns: object | None = None,
    n_subperiods: int = 16,
    max_combos: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate stateless multiple-testing diagnostics: BH/BY FDR, Deflated Sharpe Ratio (DSR), and CSCV-PBO.

    Provide at least one of ``pvalues`` (1D sequence/array, NaN-safe), ``returns`` (1D periodic
    return sequence/array), or ``strategy_returns`` (2D ``(T, N)`` matrix with ``N >= 2``
    strategies and ``T >= 2 * n_subperiods``).
    """

def reconcile_plan_fills(
    plan_id: str,
    targets: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any] | Fill],
    *,
    format_version: str = "v1",
    at: int = 0,
) -> ExecutionReconcileReport:
    """Reconcile executed fills against planned target slices under gross aggregation and fail-closed slippage rules.

    Each target mapping provides ``instrument``, ``quantity``, and ``value``; each fill is an
    ``alfars.Fill`` or a mapping with ``instrument``, ``filled_qty``, ``price``, and optional
    ``fees``, ``status`` (``"filled" | "partial" | "rejected"``), ``order_id``, and ``at``.
    """

def verify_audit_wal(
    path: str | PathLike[str],
    *,
    max_frame_bytes: int = 1_048_576,
    max_file_bytes: int = 67_108_864,
    max_json_depth: int = 64,
) -> dict[str, Any]:
    """Strictly verify a hash-chained L3 audit WAL file in read-only mode (``ReadOnlyStrict``).

    Validates both L1 physical SHA-256 frame hash chaining and L3 logical audit envelope invariants
    without mutating or truncating disk state. Raises ``ValueError`` on invalid path/bounds,
    ``FileNotFoundError`` if the path does not exist, and ``AlfarsError`` on any corruption,
    torn tail, or logical chain discontinuity.
    """

def replay_coordination_audit(
    events: Sequence[Mapping[str, object]],
    *,
    max_bytes: int = 16_777_216,
) -> list[dict[str, object]]:
    """Deterministically replay and validate a signed distributed coordination audit chain.

    Each entry in ``events`` must follow the ``SignedAuditEvent`` schema
    (``event_id``, ``kind``, ``at``, ``actor``, ``payload``, ``signature``, ``prev``).
    Non-coordination events are chain-checked and skipped; coordination events
    are validated fail-closed for canonical JSON, single authority, monotonic
    ``coordinator_generation``, sorted deduplicated ``owner_ids``, per-kind
    exact field shapes, and unique transition tuples.
    """

def verify_artifact_closure(
    closure: str | bytes | Mapping[str, Any],
) -> dict[str, Any]:
    """Seal (when unsealed) and verify canonical ``ArtifactClosure`` integrity.

    Accepts strict JSON ``str``/``bytes`` or a Python ``Mapping`` matching ``ArtifactClosure``
    (or unsealed ``ArtifactClosureInput``). Explicitly excludes ``materialized_cache_hint`` from
    canonical closure identity and fails closed with ``ValueError`` on any tamper, unknown field,
    or invalid dependency ordering.
    """

def promote_warehouse_closure(
    source_root: str | PathLike[str],
    checkpoint_root: str | PathLike[str],
    audit_wal_path: str | PathLike[str] | None,
    closure: str | bytes | Mapping[str, Any],
    target_namespace: str,
    actor: str,
    *,
    source_namespace: str | None = None,
    source_mode: Literal["research_rw", "production_ro"] = "research_rw",
    approval_id: int | str | None = None,
    production_root: str | PathLike[str] | None = None,
    max_admit_bytes: int = 16_777_216,
    signer_enabled: bool = True,
) -> dict[str, Any]:
    """Promote an ``ArtifactClosure`` from ``ResearchRw`` through signed ``AuditEngine`` and L1 ``CheckpointStore``.

    Uses WAL-backed ``AuditEngine::with_wal`` when ``audit_wal_path`` is provided (enabling durable
    idempotent replay across calls) or an in-memory ``AuditEngine`` when ``None``. When
    ``production_root`` is supplied, verifies zero-write admission into a ``ProductionRo`` store.
    """

def sweep_warehouse_blobs(
    warehouse_root: str | PathLike[str],
    blob_root: str | PathLike[str],
    *,
    mode: Literal["research_rw", "production_ro"] = "research_rw",
    research_namespace: str = "default",
    production_closures: Sequence[str | bytes | Mapping[str, Any]] | None = None,
    research_pins: Sequence[tuple[str, str] | Mapping[str, str]] | None = None,
    explicit_digests: Sequence[str] | None = None,
    max_blob_bytes: int = 67_108_864,
    max_total_bytes: int = 1_073_741_824,
    max_blob_count: int = 65_536,
) -> dict[str, Any]:
    """Execute mode-guarded L3 Mark (``BlobRetentionPolicy``) + L1 Sweep (``BlobStore``) reclamation.

    Returns ``{reachable_count, scanned, kept, deleted, reclaimed_bytes, skipped_staging}``.
    Fails closed with ``PermissionError`` on ``production_ro`` and ``ValueError`` on any tampered
    closure, invalid digest, or Phase-1 illegal entry inside ``<blob_root>/blobs/sha256/``.
    """

def validate_mine_grammar(
    expression: str,
    operators: Sequence[str],
    fields: Sequence[str],
    *,
    max_depth: int = 6,
) -> dict[str, Any]:
    """Validate a candidate expression string against closed mining operators, fields, and depth bound.

    Returns ``{admitted, canonical_expression, rejection_reason, node_count, depth, operators_used, fields_used}``.
    """

def plan_mine_allocation(
    config: MineConfig,
    *,
    external_body_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute checked conservative peak-byte allocation preflight and canonical fingerprint for ``config``.

    Returns ``{planned_peak_bytes, max_task_allocation_bytes, headroom_bytes, budget, source, request_fingerprint, gp_population_size, gp_max_generations}``.
    """

def run_gp_mine(
    train_fields: Mapping[str, Sequence[Sequence[float]]],
    train_returns: Sequence[Sequence[float]],
    validation_fields: Mapping[str, Sequence[Sequence[float]]],
    validation_returns: Sequence[Sequence[float]],
    operators: Sequence[str],
    *,
    budget: int = 20,
    seed: int = 1,
    max_cache_bytes: int = 0,
    max_task_allocation_bytes: int = 67_108_864,
    task_id: str = "py-gp-mine",
) -> dict[str, Any]:
    """Run deterministic in-memory GP expression mining over caller-supplied train/validation panels.

    Returns ``{declaration, candidates, recommendations, resolved_recommendations, confidence, valid, request_fingerprint, derived_seed, train_evaluations, validation_evaluations, validation_cache_stats}``.
    """

class BatchOrthIcReport:
    @property
    def rows(self) -> list[dict[str, Any]]: ...
    @property
    def basis_names(self) -> list[str]: ...
    @property
    def horizons(self) -> list[int]: ...
    @property
    def n_factors(self) -> int: ...
    @property
    def elapsed_ms(self) -> float: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class SessionSegment:
    def __init__(self, session_id: int, start_ms: int, end_ms: int) -> None: ...
    @property
    def session_id(self) -> int: ...
    @property
    def start_ms(self) -> int: ...
    @property
    def end_ms(self) -> int: ...
    @property
    def duration_ms(self) -> int: ...
    def contains_ms(self, ts_ms: int) -> bool: ...

class IntradayBarAxis:
    def __init__(
        self,
        bar_interval_ms: int,
        segments: Sequence[SessionSegment],
        bar_ts_ms: Sequence[int],
        session_ids: Sequence[int],
    ) -> None: ...
    @classmethod
    def from_segments(
        cls, bar_interval_ms: int, segments: Sequence[SessionSegment]
    ) -> IntradayBarAxis: ...
    @property
    def bar_interval_ms(self) -> int: ...
    @property
    def segments(self) -> list[SessionSegment]: ...
    @property
    def bar_ts_ms(self) -> NDArray[np.uint32]: ...
    @property
    def session_ids(self) -> NDArray[np.uint16]: ...
    @property
    def n_bars(self) -> int: ...
    def session_ranges(self) -> list[tuple[int, int, int]]: ...

class IntradayResearchLab:
    def __init__(self, key_column: str = "symbol", *, default_depth_eps: float = 1e-6) -> None: ...
    @property
    def key_column(self) -> str: ...
    @property
    def default_depth_eps(self) -> float: ...
    def load_day(
        self,
        path: str | PathLike[str],
        *,
        symbols: Sequence[str] | None = None,
        axis_override: IntradayBarAxis | None = None,
    ) -> Any: ...
    def symbol_index(self, panel: Any, symbol: str) -> int | None: ...
    def compute_ofi_day(
        self,
        panel: Any,
        *,
        n_levels_use: int = 5,
        depth_eps: float | None = None,
        causal_mean_depth: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> dict[str, Any]: ...
    def compute_ofi_symbol(
        self,
        panel: Any,
        symbol: str,
        *,
        n_levels_use: int = 5,
        depth_eps: float | None = None,
        causal_mean_depth: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> dict[str, Any]: ...
    def stream_day_ofi_chunks(
        self,
        path: str | PathLike[str],
        *,
        symbols: Sequence[str] | None = None,
        chunk_size: int = 32,
        n_levels_use: int = 5,
        depth_eps: float | None = None,
        axis_override: IntradayBarAxis | None = None,
    ) -> list[dict[str, Any]]: ...
    def compute_ofi_raw_ticks(
        self,
        ts_ms: Sequence[int] | NDArray[np.uint32],
        bid_prices: NDArray[np.float64] | Sequence[Sequence[float]],
        bid_vols: NDArray[np.float64] | Sequence[Sequence[float]],
        ask_prices: NDArray[np.float64] | Sequence[Sequence[float]],
        ask_vols: NDArray[np.float64] | Sequence[Sequence[float]],
        *,
        bar_interval_ms: int,
        segments: Sequence[SessionSegment],
        n_levels: int,
        depth_eps: float = 1e-6,
    ) -> dict[str, Any]: ...
    def compute_trade_imbalance(
        self,
        ts_ms: Sequence[int] | NDArray[np.uint32],
        prices: Sequence[float] | NDArray[np.float64],
        qtys: Sequence[float] | NDArray[np.float64],
        sides: Sequence[int | str] | NDArray[np.int8],
        *,
        bar_interval_ms: int,
        segments: Sequence[SessionSegment],
    ) -> dict[str, Any]: ...
    def run_cross_impact(
        self,
        days: Sequence[tuple[IntradayBarAxis, Any, Any]],
        *,
        penalty: Literal["ridge", "lasso"] = "ridge",
        alphas: Sequence[float] | None = None,
        n_alphas: int = 20,
        tol: float = 1e-6,
        max_iter: int = 1000,
        horizon_bars: int = 1,
        latency_bars: int = 0,
        val_frac: float = 0.25,
        train_days: int = 5,
        stability_lag_days: int | None = None,
        self_feature_count: int = 0,
        zero_benchmark_r2: bool = True,
    ) -> dict[str, Any]: ...
    def simulate_taker(
        self,
        axis: IntradayBarAxis,
        signals: NDArray[np.float64] | Sequence[Sequence[float]],
        bar_returns_bps: NDArray[np.float64] | Sequence[Sequence[float]],
        spread_bps: NDArray[np.float64] | Sequence[Sequence[float]],
        *,
        horizon_bars: int = 1,
        latency_bars: int = 0,
        skip_session_open_bars: int = 1,
        dollar_neutral: bool = True,
        fee_bps: float = 0.0,
        charge_session_close_cost: bool = False,
    ) -> dict[str, Any]: ...
    def simulate_passive_skew(
        self,
        axis: IntradayBarAxis,
        signals: NDArray[np.float64] | Sequence[Sequence[float]],
        bid1_prices: NDArray[np.float64] | Sequence[Sequence[float]],
        ask1_prices: NDArray[np.float64] | Sequence[Sequence[float]],
        *,
        defer_bars: int = 1,
        latency_bars: int = 0,
        step_bars: int = 1,
        skip_session_open_bars: int = 1,
        signal_threshold: float = 0.0,
    ) -> dict[str, Any]: ...

def compiled_features() -> dict[str, bool]: ...

def fit_pca_top_k(
    x: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    n_components: int = 1,
    center: bool = True,
    l1_normalize: bool = False,
    anchor_col0_positive: bool = False,
    x_new: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]: ...

def rolling_pca_residuals(
    returns: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    window: int = 20,
    k: int = 3,
    min_obs: int = 10,
    active_mask: NDArray[np.bool_] | Sequence[Sequence[bool]] | None = None,
) -> dict[str, Any]: ...

def estimate_structural_factor_risk(
    returns: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    styles: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    group_ids: NDArray[np.int64] | Sequence[int] | None = None,
    regression_weights: NDArray[np.float64] | Sequence[float] | None = None,
    min_obs: int = 20,
    min_cs_obs: int = 5,
    min_group_members: int = 3,
    include_intercept: bool = True,
    ridge_lambda: float = 1e-2,
    annualization: float = 252.0,
    factor_cov_shrinkage: float = 0.15,
    factor_cov_ridge: float = 1e-5,
    idio_winsor_quantiles: tuple[float, float] | None = None,
    idio_var_floor: float = 0.01,
    idio_var_ceil: float = 0.81,
) -> dict[str, Any]: ...

def solve_admm_qp(
    alpha: NDArray[np.float64] | Sequence[float],
    *,
    lb: NDArray[np.float64] | Sequence[float],
    ub: NDArray[np.float64] | Sequence[float],
    h_prev: NDArray[np.float64] | Sequence[float] | None = None,
    mode: Literal["long_only", "market_neutral", "signed"] = "long_only",
    diag: NDArray[np.float64] | Sequence[float] | None = None,
    factors: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    cov_dense: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 1e-4,
    turnover_l1: float = 0.0,
    turnover_l2: float = 0.0,
    max_turnover_1way: float | None = None,
    min_pos_weight: float = 0.0,
    target_sum: float = 1.0,
    gross_limit: float | None = None,
    group_ids: NDArray[np.int64] | Sequence[int] | None = None,
    group_neutral: bool = False,
    max_group_weight: float | None = None,
    group_active_bound: float | None = None,
    styles: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    style_neutral: bool = False,
    style_bounds: float | NDArray[np.float64] | Sequence[float] | None = None,
    benchmark_weights: NDArray[np.float64] | Sequence[float] | None = None,
    active_risk: bool = False,
    max_active_weight: float | None = None,
    max_off_benchmark_weight: float | None = None,
    max_ex_ante_te: float | None = None,
    enforce_target_sum: bool = True,
    net_bounds: tuple[float, float] | None = None,
    max_iter: int = 1200,
    tol: float = 1e-7,
    over_relaxation: float = 1.6,
    adapt_interval: int = 25,
    target_ex_ante_te: float | None = None,
    te_tol: float = 1e-3,
    max_te_bisection_steps: int = 10,
    fallback_to_clarabel: bool = True,
    initial_rho: float | None = None,
) -> dict[str, Any]: ...

def evaluate_factor_attribution(
    returns: NDArray[np.float64] | Sequence[float],
    factor_returns: NDArray[np.float64] | Sequence[Sequence[float]],
    factor_names: Sequence[str],
    *,
    hac_lags: int = 0,
    annualization_factor: float = 252.0,
) -> dict[str, Any]: ...

def evaluate_r2_oos(
    y_true: NDArray[np.float64] | Sequence[float],
    y_pred: NDArray[np.float64] | Sequence[float],
    *,
    zero_benchmark: bool = True,
) -> float: ...

def evaluate_within_fe_ols(
    x: NDArray[np.float64] | Sequence[float],
    y: NDArray[np.float64] | Sequence[float],
    group_ids: NDArray[np.uint64] | Sequence[int],
    *,
    min_obs: int = 2,
) -> dict[str, Any]: ...

def fit_binned_power_law(
    x: NDArray[np.float64] | Sequence[float],
    y: NDArray[np.float64] | Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]: ...

def decompose_long_short_legs(
    long_returns: NDArray[np.float64] | Sequence[float],
    short_returns: NDArray[np.float64] | Sequence[float],
    *,
    long_weight: float = 1.0,
    short_weight: float = 1.0,
    hedge_returns: NDArray[np.float64] | Sequence[float] | None = None,
    hedge_ratio: float = 1.0,
    annualization_factor: float = 252.0,
) -> dict[str, Any]: ...

def simulate_intraday_taker_bars(
    axis: IntradayBarAxis,
    signals: NDArray[np.float64] | Sequence[Sequence[float]],
    bar_returns_bps: NDArray[np.float64] | Sequence[Sequence[float]],
    spread_bps: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    horizon_bars: int = 1,
    latency_bars: int = 0,
    skip_session_open_bars: int = 1,
    dollar_neutral: bool = True,
    fee_bps: float = 0.0,
    charge_session_close_cost: bool = False,
) -> dict[str, Any]: ...

def simulate_passive_exec_skew(
    axis: IntradayBarAxis,
    signals: NDArray[np.float64] | Sequence[Sequence[float]],
    bid1_prices: NDArray[np.float64] | Sequence[Sequence[float]],
    ask1_prices: NDArray[np.float64] | Sequence[Sequence[float]],
    *,
    defer_bars: int = 1,
    latency_bars: int = 0,
    step_bars: int = 1,
    skip_session_open_bars: int = 1,
    signal_threshold: float = 0.0,
) -> dict[str, Any]: ...

def inspect_parquet_row_group_keys(
    path: str | PathLike[str],
    key_column: str = "symbol",
) -> list[dict[str, Any]]: ...

def read_parquet_row_groups_by_keys(
    path: str | PathLike[str],
    key_column: str,
    keys: Sequence[str],
    *,
    columns: Sequence[str] | None = None,
    as_format: Literal["pyarrow", "polars", "pandas"] = "pyarrow",
) -> Any: ...

__all__ = [
    "AlfarsError",
    "AlfarsLab",
    "AsofJoin",
    "BacktestComparison",
    "BacktestResult",
    "BacktestSpec",
    "BatchOrthIcReport",
    "BlendSpec",
    "BookSpec",
    "ClarabelSolverDeclaration",
    "DailyStyleDeclaration",
    "DailyStyleReport",
    "DataEnv",
    "DataSource",
    "DataSpec",
    "DateAsofJoin",
    "DeclarativeFactorBatchReport",
    "DeclarativeFactorHistory",
    "DeclarativeFactorPage",
    "DeclarativeFactorRecord",
    "DeploymentRecord",
    "DirectWeightsGuardrail",
    "DistributedTaskLimits",
    "EpochView",
    "EventAggJoin",
    "EventCountJoin",
    "EventStateJoin",
    "EventTriggerJoin",
    "ExecutionReconcileReport",
    "ExecutionSpec",
    "ExposurePreprocessDeclaration",
    "Factor",
    "FactorBoardServer",
    "FactorCandidate",
    "FactorCorrMatrix",
    "FactorLedgerReport",
    "FactorResearchProfile",
    "FactorReservation",
    "FactorWarehouse",
    "FactorWarehouseConfig",
    "Fill",
    "ForeignAsset",
    "FundamentalAsofJoin",
    "FuturesRollJoin",
    "GateReport",
    "GateRequest",
    "IncidentProtocol",
    "IntervalJoin",
    "IntradayBarAxis",
    "IntradayResearchLab",
    "IntradayRollupJoin",
    "LedoitWolfDeclaration",
    "LgbmSpec",
    "LinearSpec",
    "LivePrediction",
    "LookaheadError",
    "MineConfig",
    "MineRecommendations",
    "MiningWave",
    "MiningWaveSpec",
    "NeuralSpec",
    "OnlineExpertResult",
    "OnlineExpertSpec",
    "OptResult",
    "OptionSurfaceJoin",
    "Pipeline",
    "PipelineComparison",
    "PipelineRun",
    "PreflightCheck",
    "PseudoProdResult",
    "PureStylePortfolioReport",
    "QuantileReport",
    "QuantileReportCollection",
    "ReleasePlan",
    "RemoteHttpBackend",
    "ResearchWorkerDrainReceipt",
    "ResearchWorkerSession",
    "SessionClock",
    "SessionSegment",
    "StaticJoin",
    "StratLgbmResearch",
    "StratLinearResearch",
    "StratNeuralResearch",
    "StratPreview",
    "StrategyLedgerReport",
    "TableJoin",
    "TableSource",
    "Tearsheet",
    "TelemetryEvent",
    "TrialLedgerConfig",
    "TruncationAuditReport",
    "UniverseSpec",
    "WatchdogReport",
    "blend_sleeves",
    "compiled_features",
    "decompose_long_short_legs",
    "estimate_covariance",
    "estimate_structural_factor_risk",
    "evaluate_factor_attribution",
    "evaluate_multiple_testing",
    "evaluate_r2_oos",
    "evaluate_rank_ic",
    "evaluate_t1_nav",
    "evaluate_within_fe_ols",
    "fit_binned_power_law",
    "fit_pca_top_k",
    "inspect_parquet_row_group_keys",
    "plan_mine_allocation",
    "plan_portfolio_rebalance",
    "promote_warehouse_closure",
    "read_parquet_row_groups_by_keys",
    "reconcile_plan_fills",
    "replay_coordination_audit",
    "rolling_pca_residuals",
    "run_gp_mine",
    "simulate_intraday_taker_bars",
    "simulate_nav_backtest",
    "simulate_passive_exec_skew",
    "solve_admm_qp",
    "solve_kkt",
    "sweep_warehouse_blobs",
    "validate_mine_grammar",
    "verify_artifact_closure",
    "verify_audit_wal",
]
