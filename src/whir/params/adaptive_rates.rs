//! Prover-only search over initial rates, first and later folds, and per-round rates.
//! Prefixes with the same remaining problem share a Pareto frontier. A lower
//! bound on the suffix cost prunes prefixes that cannot beat a complete layout.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap},
    iter::once,
    ops::RangeInclusive,
    rc::Rc,
};

use ark_ff::Field;

use super::{
    cost::{commit_cost, layout_cost, round_cost, terminal_cost, Cost},
    derive::{padded_root, round_layout, solve_irs},
    embedding_degree, DeriveError, RateSchedule, Result, RoundContext, SearchParams,
    SecurityParams,
};
use crate::{
    algebra::embedding::{Embedding, Identity},
    protocols::matrix_commit::Encodable,
};

const MAX_FOLDS: u32 = 8;
const MAX_RATE: u32 = 20;

struct Label {
    cost: Cost,
    masks: usize,
    context: RoundContext,
    parent: Option<Rc<Self>>,
}

impl Label {
    fn dominates(&self, other: &Self) -> bool {
        // NTT rounding can reduce the final query count when the mask payload grows.
        self.masks == other.masks
            && self.cost.time <= other.cost.time
            && self.cost.size <= other.cost.size
    }
}

/// Minimize `weight·log₂(time) + (1−weight)·log₂(size)` within the search limits.
pub(super) fn search<M: Embedding + Default>(
    spec: &SecurityParams,
    weight: f64,
) -> Result<Vec<RoundContext>> {
    search_within::<M>(spec, weight, MAX_RATE, MAX_FOLDS)
}

/// [`search`] over inverse rates up to `max_rate` and folding factors up to `max_folds`.
fn search_within<M: Embedding + Default>(
    spec: &SecurityParams,
    weight: f64,
    max_rate: u32,
    max_folds: u32,
) -> Result<Vec<RoundContext>> {
    // Start with a feasible fixed schedule inside the search limits, if one exists.
    let seed = SearchParams {
        rate: 1,
        folds: [max_folds.min(4) as usize; 2],
        schedule: RateSchedule::Capped(max_rate),
    };
    let best = round_layout::<M>(spec, &seed)
        .ok()
        .and_then(|layout| Some((layout_cost::<M>(spec, &layout)?.score(weight), layout)));
    let mut search = Search {
        spec,
        weight,
        max_rate,
        degree: embedding_degree::<M>().ok(),
        bounds: HashMap::new(),
        pending: BTreeMap::new(),
        rounds: HashMap::new(),
        finals: HashMap::new(),
        best,
    };
    for rate in 1..=max_rate {
        let Ok(root) = padded_root::<M>(spec, rate) else {
            continue;
        };
        if let Ok(code) = solve_irs::<Identity<M::Target>>(spec, &root) {
            search.finish::<M::Target>(commit_cost(&code), 0, root, None);
        }
        for folds in 1..=max_folds {
            let source = RoundContext { folds, ..root };
            let Ok(code) = solve_irs::<M>(spec, &source) else {
                continue;
            };
            let root = Rc::new(Label {
                cost: commit_cost(&code),
                masks: 0,
                context: source,
                parent: None,
            });
            search.expand::<M>(&root, 1..=max_folds);
        }
    }
    while let Some(((_, _, folds), groups)) = search.pending.pop_first() {
        for label in groups.into_values().flatten() {
            search.expand::<Identity<M::Target>>(&Rc::new(label), folds..=folds);
        }
    }
    search
        .best
        .map(|(_, layout)| layout)
        .ok_or(DeriveError("adaptive search found no feasible layout"))
}

type Frontiers = BTreeMap<usize, Vec<Label>>;
type RoundKey = (RoundContext, RoundContext, bool);

struct Search<'a> {
    spec: &'a SecurityParams,
    weight: f64,
    max_rate: u32,
    // Embedding degree of the initial commitment; zero-knowledge final masks lift by it.
    degree: Option<usize>,
    bounds: HashMap<RoundContext, Cost>,
    // Labels awaiting expansion, largest vectors first.
    pending: BTreeMap<(Reverse<usize>, u32, u32), Frontiers>,
    rounds: HashMap<RoundKey, Option<(Cost, usize)>>,
    finals: HashMap<(RoundContext, usize, bool), Option<Cost>>,
    best: Option<(f64, Vec<RoundContext>)>,
}

impl Search<'_> {
    fn step<M: Embedding + Default>(
        &mut self,
        source: RoundContext,
        target: RoundContext,
        first: bool,
    ) -> Option<(Cost, usize)> {
        let spec = self.spec;
        *self
            .rounds
            .entry((source, target, first))
            .or_insert_with(|| round_cost::<M>(spec, &source, &target, usize::from(!first)))
    }

    // Minimize each component independently. Omit all terminal costs except the
    // revealed vector, so this bound is valid for every accumulated mask count.
    fn remaining<F: Field>(&mut self, source: RoundContext) -> Cost {
        if source.folds == 0 {
            return Cost {
                time: 0.0,
                size: source.size as f64 * F::encoded_size() as f64,
            };
        }
        if let Some(&bound) = self.bounds.get(&source) {
            return bound;
        }
        let mut bound = Cost {
            time: f64::INFINITY,
            size: f64::INFINITY,
        };
        for rate in 1..=self.max_rate {
            for folds in [0, source.folds] {
                let target = RoundContext {
                    size: source.size >> source.folds,
                    rate,
                    folds,
                };
                if let Some((step, _)) = self.step::<Identity<F>>(source, target, false) {
                    let cost = step + self.remaining::<F>(target);
                    bound.time = bound.time.min(cost.time);
                    bound.size = bound.size.min(cost.size);
                }
            }
        }
        self.bounds.insert(source, bound);
        bound
    }

    fn expand<M: Embedding + Default>(
        &mut self,
        label: &Rc<Label>,
        next_folds: RangeInclusive<u32>,
    ) {
        let source = label.context;
        let first = label.parent.is_none();
        for rate in 1..=self.max_rate {
            for folds in once(0).chain(next_folds.clone()) {
                let target = RoundContext {
                    size: source.size >> source.folds,
                    rate,
                    folds,
                };
                let Some((step, extra)) = self.step::<M>(source, target, first) else {
                    continue;
                };
                let Some(masks) = label.masks.checked_add(extra) else {
                    continue;
                };
                let cost = label.cost + step;
                let bound = cost + self.remaining::<M::Target>(target);
                // Allow for rounding when adding costs in reverse order.
                if !bound.time.is_finite()
                    || self
                        .best
                        .as_ref()
                        .is_some_and(|(best, _)| bound.score(self.weight) > best + 1e-10)
                {
                    continue;
                }
                if folds == 0 {
                    self.finish::<M::Target>(cost, masks, target, Some(label));
                    continue;
                }
                let child = Label {
                    cost,
                    masks,
                    context: target,
                    parent: Some(Rc::clone(label)),
                };
                let frontier = self
                    .pending
                    .entry((Reverse(target.size), rate, folds))
                    .or_default()
                    .entry(masks)
                    .or_default();
                if !frontier.iter().any(|old| old.dominates(&child)) {
                    frontier.retain(|old| !child.dominates(old));
                    frontier.push(child);
                }
            }
        }
    }

    fn finish<F: Field>(
        &mut self,
        cost: Cost,
        masks: usize,
        context: RoundContext,
        parent: Option<&Label>,
    ) {
        let (spec, degree) = (self.spec, self.degree);
        let incoming = parent.is_some();
        let Some(terminal) = *self
            .finals
            .entry((context, masks, incoming))
            .or_insert_with(|| terminal_cost::<F>(spec, &context, incoming, masks, degree))
        else {
            return;
        };
        let total = cost + terminal;
        let score = total.score(self.weight);
        if self.best.as_ref().is_none_or(|(best, _)| score < *best) {
            let mut layout = vec![context];
            let mut ancestor = parent;
            while let Some(label) = ancestor {
                layout.push(label.context);
                ancestor = label.parent.as_deref();
            }
            layout.reverse();
            self.best = Some((score, layout));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algebra::{
            embedding::Basefield,
            fields::{Field192, Field64_2},
        },
        decoding::DecodingRegime,
        hash::BLAKE3,
        whir::params::Mode,
    };

    #[test]
    fn larger_mask_payload_can_reduce_final_proof_size() {
        let spec = SecurityParams {
            mode: Mode::ZeroKnowledge,
            regime: DecodingRegime::Johnson,
            bits: 40,
            pow: 0,
            hash: BLAKE3,
            size: 4096,
        };
        let context = RoundContext {
            size: 128,
            rate: 6,
            folds: 1,
        };
        let target = RoundContext {
            size: 64,
            rate: 4,
            folds: 0,
        };
        let (_, extra) = round_cost::<Identity<Field192>>(&spec, &context, &target, 1).unwrap();
        // The common suffix puts the joint mask vector on either side of 128 elements.
        let prefix = |masks| Label {
            cost: Cost::default(),
            masks: masks - extra,
            context,
            parent: None,
        };
        let smaller = prefix(81);
        let larger = prefix(82);
        let finish = |label: &Label| {
            terminal_cost::<Field192>(&spec, &target, true, label.masks + extra, Some(1))
                .unwrap()
                .size
        };
        assert!(finish(&larger) < finish(&smaller));
        assert!(!smaller.dominates(&larger));
    }

    const RATES: u32 = 2;
    const FOLDS: u32 = 3;

    /// Every layout in the search space, by explicit recursion.
    fn layouts(prefix: &mut Vec<RoundContext>, rest: u32, out: &mut Vec<Vec<RoundContext>>) {
        let source = *prefix.last().unwrap();
        let size = source.size >> source.folds;
        if size == 0 {
            return;
        }
        for rate in 1..=RATES {
            for folds in [rest, 0] {
                prefix.push(RoundContext { size, rate, folds });
                if folds == 0 {
                    out.push(prefix.clone());
                } else {
                    layouts(prefix, rest, out);
                }
                prefix.pop();
            }
        }
    }

    #[test]
    fn search_matches_exhaustive_minimum() {
        type M = Basefield<Field64_2>;
        for mode in [Mode::Standard, Mode::ZeroKnowledge] {
            let spec = SecurityParams {
                mode,
                regime: DecodingRegime::Johnson,
                bits: 40,
                pow: 10,
                hash: BLAKE3,
                size: 1 << 12,
            };
            let mut all = Vec::new();
            for rate in 1..=RATES {
                let root = padded_root::<M>(&spec, rate).unwrap();
                all.push(vec![root]);
                for (first, rest) in (1..=FOLDS).flat_map(|f| (1..=FOLDS).map(move |r| (f, r))) {
                    layouts(
                        &mut vec![RoundContext {
                            folds: first,
                            ..root
                        }],
                        rest,
                        &mut all,
                    );
                }
            }
            let costs: Vec<_> = all
                .iter()
                .filter_map(|layout| layout_cost::<M>(&spec, layout))
                .collect();
            for weight in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let best = costs
                    .iter()
                    .map(|cost| cost.score(weight))
                    .fold(f64::INFINITY, f64::min);
                let layout = search_within::<M>(&spec, weight, RATES, FOLDS).unwrap();
                let found = layout_cost::<M>(&spec, &layout).unwrap().score(weight);
                assert!(
                    (found - best).abs() < 1e-9,
                    "{mode:?} {weight}: {found} vs {best}"
                );
            }
        }
    }
}
