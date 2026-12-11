//! Deterministic `xorshift64*` genetic-programming expression evolution (cr-041 A-29).

use std::collections::HashSet;
use std::sync::Arc;

use alfars_core::time::Timestamp;
use alfars_expr::parser::parse_checked_expression;
use alfars_expr::{Expr, Literal, OperatorContract, OperatorRegistry};

use crate::error::MineError;
use crate::evaluator::CheckedFitnessEvaluator;
use crate::grammar::{CandidateExpr, MAX_MINE_EXPR_DEPTH, SourceKind, SourceProvenance};
use crate::records::{MineGpExecutionDecl, MineRunRequest};

/// Non-zero fallback constant (`floor(2^64 / phi)`) preventing the zero-state fixed point.
const XORSHIFT_ZERO_FALLBACK: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic RNG (`xorshift64*`), bit-identical to baseline for every non-zero seed
/// while guarding `state == 0` against collapsing to an all-zero stream.
#[must_use]
pub(crate) fn xorshift64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 {
        XORSHIFT_ZERO_FALLBACK
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpSourceConfig {
    pub(crate) population_size: usize,
    pub(crate) max_generations: usize,
    pub(crate) operators: Vec<String>,
    pub(crate) terminals: Vec<String>,
    pub(crate) max_depth: usize,
    pub(crate) tournament_size: usize,
    pub(crate) elitism: usize,
    pub(crate) crossover_rate: f64,
    pub(crate) mutation_rate: f64,
    pub(crate) stall_generations: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Individual {
    expression: String,
    tree: Expr,
    fitness: f64,
}

impl Individual {
    fn from_tree(tree: Expr, registry: &OperatorRegistry) -> Result<Self, MineError> {
        tree.admit().map_err(|_| MineError::BudgetExceeded)?;
        let expression = tree.render_source();
        parse_checked_expression(&expression, registry).map_err(|_| MineError::Internal)?;
        Ok(Self {
            expression,
            tree,
            fitness: 0.0,
        })
    }
}

pub(crate) struct GpSource {
    config: GpSourceConfig,
    task_id: String,
    rng: u64,
    generation: usize,
    exhausted: bool,
    evaluator: Box<dyn CheckedFitnessEvaluator>,
    population: Vec<Individual>,
    emitted: HashSet<String>,
    stall: usize,
}

impl GpSource {
    /// A-29.11 construction rejections: empty operator/terminal set,
    /// `max_depth < 1`, `population_size == 0` or `> 64` (budget protection),
    /// `tournament_size == 0`, `elitism >= population_size`, rates outside `[0, 1]`.
    pub(crate) fn new(
        task_id: String,
        config: GpSourceConfig,
        seed: u64,
        evaluator: Box<dyn CheckedFitnessEvaluator>,
    ) -> Result<Self, MineError> {
        if config.population_size == 0 || config.population_size > 64 {
            return Err(MineError::Internal);
        }
        if config.max_depth < 1 {
            return Err(MineError::Internal);
        }
        if config.operators.is_empty() || config.terminals.is_empty() {
            return Err(MineError::Internal);
        }
        if config.tournament_size == 0 || config.elitism >= config.population_size {
            return Err(MineError::Internal);
        }
        if !(0.0..=1.0).contains(&config.crossover_rate)
            || !(0.0..=1.0).contains(&config.mutation_rate)
        {
            return Err(MineError::Internal);
        }
        let registry = OperatorRegistry::platform();
        for op in &config.operators {
            if registry.resolve(op).is_none() {
                return Err(MineError::Internal);
            }
        }
        Ok(Self {
            config,
            task_id,
            rng: seed,
            generation: 0,
            exhausted: false,
            evaluator,
            population: Vec::new(),
            emitted: HashSet::new(),
            stall: 0,
        })
    }

    pub(crate) fn evaluator(&self) -> &dyn CheckedFitnessEvaluator {
        self.evaluator.as_ref()
    }

    pub(crate) fn next_generation(&mut self) -> Result<Vec<CandidateExpr>, MineError> {
        if self.exhausted {
            return Ok(Vec::new());
        }
        if self.generation >= self.config.max_generations {
            self.exhausted = true;
            return Ok(Vec::new());
        }
        if self.population.is_empty() {
            self.population = self.initial_population()?;
        }
        let registry = OperatorRegistry::platform();
        let trees = self
            .population
            .iter()
            .map(|individual| parse_checked_expression(&individual.expression, &registry))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| MineError::Internal)?;
        let scores = self.evaluator.fitness_evidence_batch(&trees)?;
        for (ind, (score, _)) in self.population.iter_mut().zip(&scores) {
            ind.fitness = *score;
        }
        let mut out = Vec::with_capacity(self.population.len());
        for (i, (ind, (score, measured_dates))) in self.population.iter().zip(scores).enumerate() {
            let request_id = format!("gp-{}-{}-{}", self.task_id, self.generation, i);
            out.push(CandidateExpr {
                expression: ind.expression.clone(),
                provenance: SourceProvenance {
                    source: SourceKind::Gp,
                    request_id,
                    model_version: None,
                    prompt_hash: None,
                    at: Timestamp(0),
                },
                metadata: vec![
                    ("generation".to_string(), self.generation.to_string()),
                    ("signed_train_rank_ic".to_string(), score.to_string()),
                    ("measured_dates".to_string(), measured_dates.to_string()),
                ],
            });
        }
        let mut new_any = false;
        for ind in &self.population {
            if self.emitted.insert(ind.tree.canonical()) {
                new_any = true;
            }
        }
        self.stall = if new_any { 0 } else { self.stall + 1 };
        self.generation += 1;
        let stall_hit =
            self.config.stall_generations > 0 && self.stall >= self.config.stall_generations;
        if self.generation >= self.config.max_generations || stall_hit {
            self.exhausted = true;
        } else {
            let pop = std::mem::take(&mut self.population);
            let next = self.evolve(&pop)?;
            self.population = next;
        }
        Ok(out)
    }

    fn initial_population(&mut self) -> Result<Vec<Individual>, MineError> {
        let registry = OperatorRegistry::platform();
        let mut pop = Vec::new();
        pop.try_reserve_exact(self.config.population_size)
            .map_err(|_| MineError::BudgetExceeded)?;
        let mut seen: HashSet<String> = HashSet::new();
        seen.try_reserve(self.config.population_size)
            .map_err(|_| MineError::BudgetExceeded)?;
        // Some valid grammars have fewer canonical trees than the requested
        // population (for example one terminal plus unary `neg`). Dedup is a
        // bounded search for diversity, never an unbounded liveness promise.
        let attempt_limit = self.config.population_size.saturating_mul(65).max(1);
        for attempt in 0..attempt_limit {
            if pop.len() == self.config.population_size {
                break;
            }
            // Ramped half-and-half (A-29.2): alternating full / grow trees,
            // depth uniform in 2..=max_depth for the grow branch.
            let tree = if attempt % 2 == 0 {
                self.random_full(self.config.max_depth, &registry)?
            } else {
                let span = self.config.max_depth.saturating_sub(1).max(1);
                let d = 2 + (xorshift64(&mut self.rng) as usize % span);
                self.random_tree(d.min(self.config.max_depth), &registry)?
            };
            let canon = tree.canonical();
            if seen.insert(canon) {
                pop.push(Individual::from_tree(tree, &registry)?);
            }
        }
        if pop.is_empty() {
            pop.push(Individual::from_tree(self.random_terminal(), &registry)?);
        }
        let unique_len = pop.len();
        while pop.len() < self.config.population_size {
            // Duplicates still consume evaluation budget and are retained as
            // canonical-duplicate evidence downstream. Deterministic cycling
            // preserves the frozen population width for a finite grammar.
            let source = pop.len() % unique_len;
            pop.push(pop[source].clone());
        }
        Ok(pop)
    }

    fn random_tree(
        &mut self,
        max_depth: usize,
        registry: &OperatorRegistry,
    ) -> Result<Expr, MineError> {
        self.build_tree(max_depth, true, registry)
    }

    fn random_full(
        &mut self,
        max_depth: usize,
        registry: &OperatorRegistry,
    ) -> Result<Expr, MineError> {
        self.build_tree(max_depth, false, registry)
    }

    fn build_tree(
        &mut self,
        max_depth: usize,
        grow_root: bool,
        registry: &OperatorRegistry,
    ) -> Result<Expr, MineError> {
        enum Task {
            Build {
                remaining_depth: usize,
                path_depth: usize,
                grow: bool,
            },
            NextArg {
                remaining_depth: usize,
                path_depth: usize,
                name: String,
                schema: Vec<(bool, bool)>,
                index: usize,
                args: Vec<Arc<Expr>>,
            },
            AppendChild {
                remaining_depth: usize,
                path_depth: usize,
                name: String,
                schema: Vec<(bool, bool)>,
                index: usize,
                args: Vec<Arc<Expr>>,
            },
        }

        let mut tasks = vec![Task::Build {
            remaining_depth: max_depth,
            path_depth: 1,
            grow: grow_root,
        }];
        let mut values = Vec::new();
        let mut nodes = 0usize;
        let mut edges = 0usize;
        while let Some(task) = tasks.pop() {
            match task {
                Task::Build {
                    remaining_depth,
                    path_depth,
                    grow,
                } => {
                    if path_depth > alfars_expr::ast::MAX_PROGRAM_DEPTH {
                        return Err(MineError::BudgetExceeded);
                    }
                    nodes = nodes.checked_add(1).ok_or(MineError::BudgetExceeded)?;
                    if nodes > alfars_expr::ast::MAX_PROGRAM_NODES {
                        return Err(MineError::BudgetExceeded);
                    }
                    let terminal =
                        remaining_depth <= 1 || (grow && (xorshift64(&mut self.rng) % 100) < 25);
                    if terminal {
                        values.push(self.random_terminal());
                        continue;
                    }
                    let name = self.config.operators
                        [xorshift64(&mut self.rng) as usize % self.config.operators.len()]
                    .clone();
                    let contract = registry.resolve(&name).ok_or(MineError::Internal)?;
                    tasks.push(Task::NextArg {
                        remaining_depth,
                        path_depth,
                        name,
                        schema: schema_shape(contract),
                        index: 0,
                        args: Vec::new(),
                    });
                }
                Task::NextArg {
                    remaining_depth,
                    path_depth,
                    name,
                    schema,
                    index,
                    mut args,
                } => {
                    let Some(&(is_parameter, optional)) = schema.get(index) else {
                        values.push(Expr::Call { name, args });
                        continue;
                    };
                    if is_parameter {
                        if !optional || (xorshift64(&mut self.rng) % 100) < 80 {
                            nodes = nodes.checked_add(1).ok_or(MineError::BudgetExceeded)?;
                            edges = edges.checked_add(1).ok_or(MineError::BudgetExceeded)?;
                            let parameter_depth =
                                path_depth.checked_add(1).ok_or(MineError::BudgetExceeded)?;
                            if nodes > alfars_expr::ast::MAX_PROGRAM_NODES
                                || edges > alfars_expr::ast::MAX_PROGRAM_EDGES
                                || parameter_depth > alfars_expr::ast::MAX_PROGRAM_DEPTH
                            {
                                return Err(MineError::BudgetExceeded);
                            }
                            let window = 2 + (xorshift64(&mut self.rng) as usize % 59);
                            args.push(Arc::new(Expr::Literal(Literal::Integer(window as i64))));
                        }
                        tasks.push(Task::NextArg {
                            remaining_depth,
                            path_depth,
                            name,
                            schema,
                            index: index + 1,
                            args,
                        });
                    } else {
                        edges = edges.checked_add(1).ok_or(MineError::BudgetExceeded)?;
                        if edges > alfars_expr::ast::MAX_PROGRAM_EDGES {
                            return Err(MineError::BudgetExceeded);
                        }
                        tasks.push(Task::AppendChild {
                            remaining_depth,
                            path_depth,
                            name,
                            schema,
                            index,
                            args,
                        });
                        tasks.push(Task::Build {
                            remaining_depth: remaining_depth.saturating_sub(1),
                            path_depth: path_depth
                                .checked_add(1)
                                .ok_or(MineError::BudgetExceeded)?,
                            grow: true,
                        });
                    }
                }
                Task::AppendChild {
                    remaining_depth,
                    path_depth,
                    name,
                    schema,
                    index,
                    mut args,
                } => {
                    let child = values.pop().ok_or(MineError::Internal)?;
                    args.push(Arc::new(child));
                    tasks.push(Task::NextArg {
                        remaining_depth,
                        path_depth,
                        name,
                        schema,
                        index: index + 1,
                        args,
                    });
                }
            }
        }
        let tree = values.pop().ok_or(MineError::Internal)?;
        tree.admit().map_err(|_| MineError::BudgetExceeded)?;
        let generated = tree.render_source();
        parse_checked_expression(&generated, registry).map_err(|_| MineError::Internal)?;
        Ok(tree)
    }

    fn random_terminal(&mut self) -> Expr {
        let name = self.config.terminals
            [xorshift64(&mut self.rng) as usize % self.config.terminals.len()]
        .clone();
        Expr::Column(format!("1d:{name}"))
    }

    fn evolve(&mut self, pop: &[Individual]) -> Result<Vec<Individual>, MineError> {
        let registry = OperatorRegistry::platform();
        let mut next: Vec<Individual> = Vec::with_capacity(pop.len());
        // Elitism (A-29.4): top `elitism` by fitness pass through unchanged
        // (stable sort keeps ties deterministic in population order).
        let mut ranked: Vec<usize> = (0..pop.len()).collect();
        ranked.sort_by(|&a, &b| pop[b].fitness.total_cmp(&pop[a].fitness));
        for &idx in ranked.iter().take(self.config.elitism) {
            next.push(pop[idx].clone());
        }
        while next.len() < pop.len() {
            let p1 = self.tournament(pop);
            let p2 = self.tournament(pop);
            let (mut c1, mut c2) = if self.next_prob() < self.config.crossover_rate {
                self.crossover(&pop[p1], &pop[p2], &registry)?
            } else {
                (pop[p1].clone(), pop[p2].clone())
            };
            if self.next_prob() < self.config.mutation_rate {
                self.mutate(&mut c1, &registry)?;
            }
            if self.next_prob() < self.config.mutation_rate {
                self.mutate(&mut c2, &registry)?;
            }
            next.push(c1);
            if next.len() < pop.len() {
                next.push(c2);
            }
        }
        Ok(next)
    }

    fn next_prob(&mut self) -> f64 {
        (xorshift64(&mut self.rng) % 10_001) as f64 / 10_000.0
    }

    fn tournament(&mut self, pop: &[Individual]) -> usize {
        let mut best = (xorshift64(&mut self.rng) as usize) % pop.len();
        for _ in 1..self.config.tournament_size {
            let i = (xorshift64(&mut self.rng) as usize) % pop.len();
            if pop[i].fitness > pop[best].fitness {
                best = i;
            }
        }
        best
    }

    fn crossover(
        &mut self,
        a: &Individual,
        b: &Individual,
        registry: &OperatorRegistry,
    ) -> Result<(Individual, Individual), MineError> {
        let paths_a = collect_paths(&a.tree);
        let paths_b = collect_paths(&b.tree);
        let pa = paths_a[xorshift64(&mut self.rng) as usize % paths_a.len()].clone();
        let pb = paths_b[xorshift64(&mut self.rng) as usize % paths_b.len()].clone();
        let sa = subtree_at(&a.tree, &pa);
        let sb = subtree_at(&b.tree, &pb);
        let c1 = replace(&a.tree, &pa, sb);
        let c2 = replace(&b.tree, &pb, sa);
        // A-29.5: depth > max_depth -> reject this crossover, fall back to
        // parent clones.
        if depth(&c1) > self.config.max_depth || depth(&c2) > self.config.max_depth {
            return Ok((a.clone(), b.clone()));
        }
        let Ok(c1) = Individual::from_tree(c1, registry) else {
            return Ok((a.clone(), b.clone()));
        };
        let Ok(c2) = Individual::from_tree(c2, registry) else {
            return Ok((a.clone(), b.clone()));
        };
        Ok((c1, c2))
    }

    fn mutate(
        &mut self,
        ind: &mut Individual,
        registry: &OperatorRegistry,
    ) -> Result<(), MineError> {
        let original = ind.clone();
        let paths = collect_paths(&ind.tree);
        let path = paths[xorshift64(&mut self.rng) as usize % paths.len()].clone();
        let node = subtree_at(&ind.tree, &path);
        match (xorshift64(&mut self.rng) % 3, &node) {
            // Point mutation (A-29.6): replace operator with a shape-compatible
            // operator, or terminal with another terminal.
            (0, Expr::Call { name, args }) => {
                let candidates = compatible_operator_names(&self.config, registry, name);
                if !candidates.is_empty() {
                    let op =
                        candidates[xorshift64(&mut self.rng) as usize % candidates.len()].clone();
                    let tree = Expr::Call {
                        name: op,
                        args: args.clone(),
                    };
                    ind.tree = replace(&ind.tree, &path, tree);
                }
            }
            (0, Expr::Column(field)) => {
                let (_, cur) = alfars_expr::ast::split_field(field);
                let others: Vec<&String> = self
                    .config
                    .terminals
                    .iter()
                    .filter(|t| t.as_str() != cur)
                    .collect();
                if !others.is_empty() {
                    let pick = others[xorshift64(&mut self.rng) as usize % others.len()];
                    ind.tree = replace(&ind.tree, &path, Expr::Column(format!("1d:{pick}")));
                }
            }
            // Subtree mutation (A-29.6): replace with a fresh tree bounded by
            // the remaining depth.
            (1, _) => {
                let remaining = self.config.max_depth.saturating_sub(path.len()).max(1);
                let fresh = self.random_tree(remaining, registry)?;
                ind.tree = replace(&ind.tree, &path, fresh);
            }
            // Window mutation (A-29.6): +/-1..20 on integer parameters.
            (2, Expr::Literal(Literal::Integer(v))) => {
                let delta = 1 + (xorshift64(&mut self.rng) % 20) as i64;
                let sign = if xorshift64(&mut self.rng).is_multiple_of(2) {
                    1
                } else {
                    -1
                };
                let nv = (v + sign * delta).clamp(2, 120);
                ind.tree = replace(&ind.tree, &path, Expr::Literal(Literal::Integer(nv)));
            }
            (2, _) => {}
            (_, _) => {}
        }
        if ind.tree.admit().is_err() {
            *ind = original;
            return Ok(());
        }
        let expression = ind.tree.render_source();
        if parse_checked_expression(&expression, registry).is_err() {
            *ind = original;
            return Ok(());
        }
        ind.expression = expression;
        Ok(())
    }
}

/// Derives the frozen canonical GP hyperparameter declaration for `(request, seed)`.
pub fn gp_execution_decl(
    request: &MineRunRequest,
    seed: u64,
) -> Result<MineGpExecutionDecl, MineError> {
    request.validate().map_err(|_| MineError::Internal)?;
    let budget = usize::try_from(request.budget).map_err(|_| MineError::BudgetExceeded)?;
    let population = 50usize.min(budget / 2);
    if population < 2 {
        return Err(MineError::BudgetExceeded);
    }
    let generations = ((budget - population) / population).max(1);
    let population_size = u64::try_from(population).map_err(|_| MineError::BudgetExceeded)?;
    let max_generations = u64::try_from(generations).map_err(|_| MineError::BudgetExceeded)?;
    let max_depth = u64::try_from(MAX_MINE_EXPR_DEPTH).map_err(|_| MineError::BudgetExceeded)?;
    let elitism =
        u64::try_from(2usize.min(population - 1)).map_err(|_| MineError::BudgetExceeded)?;
    Ok(MineGpExecutionDecl {
        algorithm: "alfars-gp-deterministic".into(),
        population_size,
        max_generations,
        operators: request.operators.clone(),
        terminals: request.fields.clone(),
        max_depth,
        tournament_size: 3,
        elitism,
        crossover_rate: 0.8,
        mutation_rate: 0.2,
        stall_generations: 5,
        seed,
    })
}

// ---------------------------------------------------------------------------
// Expression tree helpers (GP-internal; deterministic traversal order)
// ---------------------------------------------------------------------------

fn depth(e: &Expr) -> usize {
    e.admit().map(|stats| stats.max_depth).unwrap_or(usize::MAX)
}

/// Pre-order node paths: `path[0]` selects the child index at each level.
fn collect_paths(e: &Expr) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut stack = vec![(e, Vec::new())];
    let mut seen = HashSet::new();
    while let Some((node, path)) = stack.pop() {
        if !seen.insert(node as *const Expr as usize) {
            continue;
        }
        out.push(path.clone());
        // A Let's binding allocation may be referenced from its body. Treat
        // the admitted Let as one atomic GP subtree: rebuilding any internal
        // path without simultaneously rewiring those reference edges would
        // sever the owner relation. Whole-Let crossover/replacement remains
        // valid, while its DAG never expands into one path per reference.
        if matches!(node, Expr::Let { .. }) {
            continue;
        }
        for index in (0..node.child_count()).rev() {
            if let Some(child) = node.child_at(index) {
                let mut child_path = path.clone();
                child_path.push(index);
                stack.push((child.as_ref(), child_path));
            }
        }
    }
    out
}

fn subtree_at(e: &Expr, path: &[usize]) -> Expr {
    let mut current = e;
    for &index in path {
        let Some(child) = current.child_at(index) else {
            return current.clone();
        };
        current = child.as_ref();
    }
    current.clone()
}

fn replace(e: &Expr, path: &[usize], new: Expr) -> Expr {
    let mut current = e;
    let mut parents = Vec::with_capacity(path.len());
    for &index in path {
        let Some(child) = current.child_at(index) else {
            return e.clone();
        };
        parents.push((current, index));
        current = child.as_ref();
    }
    let mut replacement = new;
    while let Some((parent, index)) = parents.pop() {
        replacement = replace_direct_child(parent, index, replacement);
    }
    replacement
}

fn replace_direct_child(e: &Expr, index: usize, new: Expr) -> Expr {
    match e {
        Expr::Call { name, args } => {
            let mut new_args = args.clone();
            new_args[index] = Arc::new(new);
            Expr::Call {
                name: name.clone(),
                args: new_args,
            }
        }
        Expr::Binary { left, right, op } => {
            if index == 0 {
                Expr::Binary {
                    left: Arc::new(new),
                    right: right.clone(),
                    op: op.clone(),
                }
            } else {
                Expr::Binary {
                    left: left.clone(),
                    right: Arc::new(new),
                    op: op.clone(),
                }
            }
        }
        Expr::Unary { op, .. } => Expr::Unary {
            op: op.clone(),
            expr: Arc::new(new),
        },
        Expr::VectorReduce { op, .. } => Expr::VectorReduce {
            expr: Arc::new(new),
            op: *op,
        },
        Expr::VectorIndex { index, .. } => Expr::VectorIndex {
            expr: Arc::new(new),
            index: *index,
        },
        Expr::Align { rule, target, .. } => Expr::Align {
            expr: Arc::new(new),
            rule: *rule,
            target: *target,
        },
        Expr::GroupBy { keys, .. } => Expr::GroupBy {
            expr: Arc::new(new),
            keys: keys.clone(),
        },
        Expr::Let {
            name,
            binding,
            body,
        } => {
            if index == 0 {
                Expr::Let {
                    name: name.clone(),
                    binding: Arc::new(new),
                    body: body.clone(),
                }
            } else {
                Expr::Let {
                    name: name.clone(),
                    binding: binding.clone(),
                    body: Arc::new(new),
                }
            }
        }
        Expr::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            let (c, t, e2) = match index {
                0 => (Arc::new(new), then_expr.clone(), else_expr.clone()),
                1 => (condition.clone(), Arc::new(new), else_expr.clone()),
                _ => (condition.clone(), then_expr.clone(), Arc::new(new)),
            };
            Expr::Conditional {
                condition: c,
                then_expr: t,
                else_expr: e2,
            }
        }
        Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => e.clone(),
    }
}

fn schema_shape(c: &OperatorContract) -> Vec<(bool, bool)> {
    c.input_schema
        .iter()
        .map(|a| (a.is_parameter, a.optional))
        .collect()
}

fn compatible_operator_names(
    config: &GpSourceConfig,
    registry: &OperatorRegistry,
    current: &str,
) -> Vec<String> {
    let cur = match registry.resolve(current) {
        Some(c) => schema_shape(c),
        None => return Vec::new(),
    };
    let mut out = Vec::new();
    for name in &config.operators {
        if let Some(c) = registry.resolve(name)
            && schema_shape(c) == cur
        {
            out.push(name.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{MineExternalCandidateDisposition, classify_candidate};

    struct TrivialEvaluator;

    impl CheckedFitnessEvaluator for TrivialEvaluator {
        fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
            Ok(1.0)
        }

        fn fitness_batch(&self, exprs: &[alfars_expr::CheckedExpr]) -> Result<Vec<f64>, MineError> {
            Ok(vec![1.0; exprs.len()])
        }
    }

    fn gp_config() -> GpSourceConfig {
        GpSourceConfig {
            population_size: 10,
            max_generations: 3,
            operators: vec!["ts_mean".to_string()],
            terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
            max_depth: 6,
            tournament_size: 3,
            elitism: 2,
            crossover_rate: 0.8,
            mutation_rate: 0.2,
            stall_generations: 5,
        }
    }

    fn gp_source(task_id: &str, cfg: &GpSourceConfig, seed: u64) -> GpSource {
        GpSource::new(
            task_id.to_string(),
            cfg.clone(),
            seed,
            Box::new(TrivialEvaluator),
        )
        .expect("valid gp config")
    }

    #[test]
    fn xorshift64_zero_seed_guard_never_collapses() {
        let mut state = 0u64;
        let first = xorshift64(&mut state);
        let second = xorshift64(&mut state);
        assert_ne!(first, 0);
        assert_ne!(state, 0);
        assert_ne!(first, second);
    }

    #[test]
    fn mine_checked_gp_invalid_parameter_rejected_before_fitness() {
        let registry = OperatorRegistry::platform();
        let invalid = Expr::Call {
            name: "ts_mean".to_string(),
            args: vec![
                Arc::new(Expr::Column("1d:close".to_string())),
                Arc::new(Expr::Call {
                    name: "ts_mean".to_string(),
                    args: vec![
                        Arc::new(Expr::Column("1d:low".to_string())),
                        Arc::new(Expr::Literal(Literal::Integer(5))),
                    ],
                }),
            ],
        };

        assert!(matches!(
            Individual::from_tree(invalid, &registry),
            Err(MineError::Internal)
        ));
    }

    #[test]
    fn expr_gp_let_owned_dag_paths_are_atomic_and_linear() {
        let registry = OperatorRegistry::platform();
        let let_dag = alfars_expr::parse_checked_program(
            "x = power(1d:close, 2); y = ts_mean(x, 3); add(y, y)",
            &registry,
        )
        .expect("admitted Let DAG")
        .into_normalized();
        let expression = Expr::Unary {
            op: "neg".to_string(),
            expr: Arc::new(let_dag),
        };
        assert_eq!(collect_paths(&expression), vec![vec![], vec![0]]);

        let replaced = replace(&expression, &[0], Expr::Column("1d:close".to_string()));
        replaced.admit().expect("whole-Let replacement stays owned");
    }

    #[test]
    fn lane2_mine_gp_deterministic_golden() {
        let cfg = gp_config();
        let mut a = gp_source("t", &cfg, 42);
        let mut b = gp_source("t", &cfg, 42);
        let mut seq_a = Vec::new();
        loop {
            let ca = a.next_generation().unwrap();
            let cb = b.next_generation().unwrap();
            assert_eq!(ca, cb, "same seed/config => bitwise identical batch");
            if ca.is_empty() {
                break;
            }
            seq_a.extend(ca);
        }
        assert_eq!(seq_a.len(), cfg.population_size * cfg.max_generations);
        assert_eq!(
            seq_a[0].expression,
            "ts_mean(ts_mean(ts_mean(ts_mean(1d:high, 30, 13), 54, 60), 39, 23), 43, 21)"
        );
    }

    #[test]
    fn lane2_mine_gp_elitism_preserved() {
        let cfg = GpSourceConfig {
            crossover_rate: 0.0,
            mutation_rate: 0.0,
            ..gp_config()
        };
        let mut s = gp_source("t", &cfg, 42);
        let g0 = s.next_generation().unwrap();
        assert_eq!(g0.len(), cfg.population_size);
        let elite: Vec<String> = g0[..cfg.elitism]
            .iter()
            .map(|c| c.expression.clone())
            .collect();
        let g1 = s.next_generation().unwrap();
        for e in elite {
            assert!(g1.iter().any(|c| c.expression == e), "elite {e} lost");
        }
    }

    #[test]
    fn lane2_mine_gp_depth_bound_invariants() {
        let cfg = GpSourceConfig {
            max_depth: 3,
            max_generations: 4,
            ..gp_config()
        };
        let registry = OperatorRegistry::platform();
        let mut s = gp_source("t", &cfg, 7);
        let mut total = 0usize;
        loop {
            let batch = s.next_generation().unwrap();
            if batch.is_empty() {
                break;
            }
            for c in &batch {
                assert!(
                    matches!(
                        classify_candidate(
                            &c.expression,
                            &cfg.operators,
                            &cfg.terminals,
                            3,
                            &registry
                        ),
                        MineExternalCandidateDisposition::Accepted { .. }
                    ),
                    "depth/grammar violation: {}",
                    c.expression
                );
            }
            total += batch.len();
        }
        assert_eq!(total, cfg.population_size * cfg.max_generations);
    }

    #[test]
    fn lane2_mine_gp_stall_terminates() {
        let cfg = GpSourceConfig {
            population_size: 8,
            max_generations: 100,
            crossover_rate: 0.0,
            mutation_rate: 0.0,
            elitism: 2,
            stall_generations: 2,
            ..gp_config()
        };
        let mut s = gp_source("t", &cfg, 1);
        let mut batches = 0usize;
        loop {
            let b = s.next_generation().unwrap();
            if b.is_empty() {
                break;
            }
            batches += 1;
            assert!(batches <= 5, "stall must terminate early");
        }
        // gen0 = new candidates; gen1/gen2 = no canonical-new -> stall=2 termination.
        assert_eq!(batches, 3);
    }
}
