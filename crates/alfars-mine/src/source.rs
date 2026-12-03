//! Expression source plumbing (L2-P4; cr-l2-010 A-22; cr-041 A-29/A-30).
//! GP/external/manual are the same `ExprSource` abstraction; GP lives in its
//! own `gp` module, while source plumbing stays here.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use alfars_core::temporal::Timestamp;
use alfars_expr::OperatorRegistry;

use super::gp::Individual;
use super::{
    CandidateExpr, ExprGrammar, ExprSource, ExternalModelSourceConfig, MineError, SourceCtx,
    SourceKind, SourceProvenance, SourceState, check_candidate_expression,
};

// ---------------------------------------------------------------------------
// SourceState payload (appendix A; SourceCtx lives in mine/mod.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum SourceStateInner {
    Manual {
        cursor: usize,
    },
    Gp {
        generation: usize,
        rng: u64,
        population: Vec<Individual>,
        emitted: HashSet<String>,
        stall: usize,
    },
    External {
        cursor: usize,
        batches: usize,
        rejected: usize,
    },
}

// ---------------------------------------------------------------------------
// Manual source (assembly injection candidate table)
// ---------------------------------------------------------------------------

pub struct ManualSource {
    candidates: Vec<CandidateExpr>,
    cursor: usize,
}

impl ManualSource {
    pub fn new(candidates: Vec<CandidateExpr>) -> Self {
        Self {
            candidates,
            cursor: 0,
        }
    }
}

impl ExprSource for ManualSource {
    fn next_candidates(&mut self, _ctx: &SourceCtx) -> Result<Vec<CandidateExpr>, MineError> {
        if self.cursor >= self.candidates.len() {
            return Ok(Vec::new());
        }
        let out = self.candidates[self.cursor..].to_vec();
        self.cursor = self.candidates.len();
        Ok(out)
    }

    fn snapshot(&self) -> SourceState {
        SourceState {
            inner: SourceStateInner::Manual {
                cursor: self.cursor,
            },
        }
    }

    fn resume(&mut self, state: &SourceState) -> Result<(), MineError> {
        match &state.inner {
            SourceStateInner::Manual { cursor } => {
                self.cursor = *cursor;
                Ok(())
            }
            _ => Err(MineError::CheckpointInvalid),
        }
    }
}

// ---------------------------------------------------------------------------
// External model source (idempotent replay adapter; provider seam; cr-041 A-30)
// ---------------------------------------------------------------------------

/// Internal provider seam (A-30.7): generates raw candidate strings.
/// Not part of the public contract surface.
pub struct LlmRequest {
    pub request_id: String,
    pub model: String,
    pub template: String,
    pub temperature: f64,
    pub max_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LlmCandidate {
    pub expression: String,
    pub rationale: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LlmProviderError {
    Retryable(String),
    Permanent(String),
}

pub trait ExternalCandidateProvider {
    fn candidates(&self, request: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError>;
}

pub struct ExternalModelSource {
    config: ExternalModelSourceConfig,
    provider: Box<dyn ExternalCandidateProvider>,
    grammar: ExprGrammar,
    cursor: usize,
    batches: usize,
    rejected: usize,
    done: bool,
    replay: HashMap<String, Vec<CandidateExpr>>,
}

impl ExternalModelSource {
    pub fn new(
        config: ExternalModelSourceConfig,
        provider: Box<dyn ExternalCandidateProvider>,
        grammar: ExprGrammar,
    ) -> Self {
        Self {
            config,
            provider,
            grammar,
            cursor: 0,
            batches: 0,
            rejected: 0,
            done: false,
            replay: HashMap::new(),
        }
    }

    /// Number of candidates rejected by parse/grammar gating (A-30.3).
    pub fn rejected_count(&self) -> usize {
        self.rejected
    }
}

impl ExprSource for ExternalModelSource {
    fn next_candidates(&mut self, ctx: &SourceCtx) -> Result<Vec<CandidateExpr>, MineError> {
        if self.done {
            return Ok(Vec::new());
        }
        if self.cursor >= self.config.max_candidates {
            self.done = true;
            return Ok(Vec::new());
        }
        // A-22.3/N-2: request_id = hash(fingerprint || batch_index || provider
        // || model || template). The frozen source seam carries the A-22.1
        // fingerprint digest (ctx.seed) rather than the raw fingerprint, so
        // the digest enters the hash in place of the raw string (same
        // fingerprint-binding property; drift note in B5 T3 report).
        let request_id = {
            let mut hasher = Sha256::new();
            hasher.update(
                format!(
                    "{:016x}|{}|{}|{}|{}",
                    ctx.seed,
                    self.batches,
                    self.config.provider,
                    self.config.model,
                    self.config.request_template
                )
                .as_bytes(),
            );
            let digest = hasher.finalize();
            digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        // A-30.4: same request_id replay = cache hit, no duplicate request.
        if let Some(cached) = self.replay.get(&request_id) {
            self.batches += 1;
            return Ok(cached.clone());
        }
        let llm_request = LlmRequest {
            request_id: request_id.clone(),
            model: self.config.model.clone(),
            template: self.config.request_template.clone(),
            temperature: self.config.temperature,
            max_tokens: self.config.max_tokens,
        };
        let raw = self
            .provider
            .candidates(&llm_request)
            .map_err(|_| MineError::SourceUnavailable)?;
        // A-30.6: parse + grammar gate before acceptance; invalid candidates
        // are skipped and counted as rejected (A-30.3).
        let registry = OperatorRegistry::platform();
        let mut accepted = Vec::new();
        for (i, c) in raw.into_iter().enumerate() {
            let candidate = CandidateExpr {
                expression: c.expression,
                provenance: SourceProvenance {
                    source: SourceKind::ExternalModel,
                    request_id: request_id.clone(),
                    model_version: Some(self.config.model.clone()),
                    prompt_hash: Some(simple_hash(&self.config.request_template).to_string()),
                    at: Timestamp(0),
                },
                metadata: vec![("index".to_string(), i.to_string())],
            };
            if check_candidate_expression(candidate.clone(), &self.grammar, &registry).is_err() {
                self.rejected += 1;
                continue;
            }
            accepted.push(candidate);
        }
        if accepted.is_empty() {
            // A-30.3: all candidates invalid → SourceUnavailable (explicit).
            return Err(MineError::SourceUnavailable);
        }
        self.replay.insert(request_id, accepted.clone());
        self.cursor += accepted.len().max(1);
        self.batches += 1;
        Ok(accepted)
    }

    fn snapshot(&self) -> SourceState {
        SourceState {
            inner: SourceStateInner::External {
                cursor: self.cursor,
                batches: self.batches,
                rejected: self.rejected,
            },
        }
    }

    fn resume(&mut self, state: &SourceState) -> Result<(), MineError> {
        match &state.inner {
            SourceStateInner::External {
                cursor,
                batches,
                rejected,
            } => {
                self.cursor = *cursor;
                self.batches = *batches;
                self.rejected = *rejected;
                self.done = self.cursor >= self.config.max_candidates;
                Ok(())
            }
            _ => Err(MineError::CheckpointInvalid),
        }
    }
}

pub fn simple_hash(s: &str) -> u64 {
    // SHA-256 (cr-l2-010 A-21.1 alignment; R2 C-1), truncated to u64 with
    // fixed byte order; call sites unchanged.
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes(digest[..8].try_into().expect("sha256 digest >= 8 bytes"))
}
