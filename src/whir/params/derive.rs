//! Construction and execution use the same bounds and mask dimensions.
use ark_ff::Field;
use security::{grind_to_at, round_bits, standard_ood_bits};
use thiserror::Error;

use super::{
    adaptive_rates, embedding_degree, masks, require, security, DecodingRegime, Layout, Params,
    ProtocolConfig, ProtocolSpec, RateSchedule, Result, RoundConfig, RoundContext, RoundLayout,
    SearchParams, SecurityParams, WitnessMaskConfig,
};
use crate::{
    algebra::embedding::{Embedding, Identity},
    bits::Bits,
    decoding::rate,
    protocols::{
        basecase::Config as BasecaseConfig,
        code_switch::Config as CodeSwitchConfig,
        irs_commit::{Config as IrsConfig, IrsParams, IrsParamsError},
        sumcheck::{Config as SumcheckConfig, SumcheckMaskLen, SumcheckMode},
    },
    type_info::Typed,
};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{0}")]
pub struct DeriveError(pub &'static str);

impl From<IrsParamsError> for DeriveError {
    fn from(error: IrsParamsError) -> Self {
        Self(match error {
            IrsParamsError::InvalidDimensions => "invalid code dimensions",
            IrsParamsError::InvalidRate { .. } => "invalid rate",
            IrsParamsError::InvalidSecurityTarget { .. } => "invalid security target",
            IrsParamsError::UnsupportedField => "no NTT engine for the field",
            IrsParamsError::CodewordTooLong { .. } => "codeword exceeds NTT order",
            IrsParamsError::RateTooHigh { .. } => "rate too high for query soundness",
            IrsParamsError::UnsupportedHash => "hash engine cannot hash Merkle nodes",
        })
    }
}

impl SecurityParams {
    fn validate(&self) -> Result<()> {
        require(
            !self.mode.is_zk() || self.regime == DecodingRegime::Johnson,
            "zero-knowledge mode requires Johnson decoding",
        )?;
        require(
            self.size.is_power_of_two(),
            "vector length must be a power of two",
        )
    }
}

impl Layout {
    /// Select a candidate on the prover. Validate it with [`ProtocolConfig::try_new`]
    /// before sharing it. The verifier never needs search preferences.
    pub fn select<M: Embedding + Default>(
        spec: &SecurityParams,
        search: &SearchParams,
    ) -> Result<Self> {
        spec.validate()?;
        let mut contexts = round_layout::<M>(spec, search)?;
        let last = contexts.pop().ok_or(DeriveError("missing terminal code"))?;
        Ok(Self {
            rounds: contexts
                .into_iter()
                .map(|ctx| RoundLayout {
                    rate: ctx.rate,
                    folds: ctx.folds,
                })
                .collect(),
            final_rate: last.rate,
        })
    }

    fn contexts<M: Embedding + Default>(&self, spec: &SecurityParams) -> Result<Vec<RoundContext>> {
        require(
            self.rounds.len() < usize::BITS as usize,
            "too many folding blocks",
        )?;
        require(
            self.final_rate > 0 && self.rounds.iter().all(|r| r.rate > 0),
            "inverse rates must be positive",
        )?;
        let rate = self.rounds.first().map_or(self.final_rate, |r| r.rate);
        let mut size = padded_root::<M>(spec, rate)?.size;
        let mut contexts = Vec::with_capacity(self.rounds.len() + 1);
        for &RoundLayout { rate, folds } in &self.rounds {
            require(folds > 0 && folds <= size.ilog2(), "invalid folding factor")?;
            contexts.push(RoundContext { size, rate, folds });
            size >>= folds;
        }
        contexts.push(RoundContext {
            size,
            rate: self.final_rate,
            folds: 0,
        });
        Ok(contexts)
    }
}

impl<M: Embedding + Default> ProtocolConfig<M> {
    /// Select and validate a layout on the prover.
    pub fn derive(params: Params) -> Result<Self> {
        let (security, search) = params.split();
        let layout = Layout::select::<M>(&security, &search)?;
        Self::try_new(&security, &layout)
    }

    /// Reconstruct all commitments and check every round against the local
    /// verifier policy. This path does not invoke parameter search.
    pub fn try_new(spec: &SecurityParams, public: &Layout) -> Result<Self> {
        spec.validate()?;
        let layout = public.contexts::<M>(spec)?;
        let has_rounds = layout.len() > 1;
        let targets = layout
            .iter()
            .skip(usize::from(has_rounds))
            .map(|ctx| solve_irs(spec, ctx))
            .collect::<Result<Vec<_>>>()?;
        let first = has_rounds
            .then(|| solve_irs::<M>(spec, &layout[0]))
            .transpose()?;
        let mut config = Self {
            request: ProtocolSpec {
                embedding: Typed::new(M::default()),
                params: *spec,
                layout: public.clone(),
            },
            first,
            targets,
            joint_masks: None,
        };
        if let Some(first) = &config.first {
            round(spec, first, &config.targets[0], 0)?;
        }
        for (index, codes) in config.targets.windows(2).enumerate() {
            round(spec, &codes[0], &codes[1], index + 1)?;
        }
        let _ = terminal(spec, config.final_commit(), usize::from(has_rounds))?;
        if spec.mode.is_zk() {
            let sumchecks: Vec<_> = layout[..layout.len() - 1]
                .iter()
                .map(|ctx| 2 * ctx.folds as usize + 1)
                .collect();
            let witnesses = (0..=config.num_rounds())
                .map(|i| config.witness_mask(i).unwrap().num_coefficients())
                .collect::<Result<Vec<_>>>()?;
            let degree = if has_rounds {
                embedding_degree::<M>()?
            } else {
                1
            };
            config.joint_masks = Some(masks::joint_code(
                spec,
                &sumchecks,
                &witnesses,
                config.final_commit(),
                degree,
            )?);
        }
        Ok(config)
    }
}

pub(super) fn round<'a, M: Embedding>(
    spec: &SecurityParams,
    source: &'a IrsConfig<M>,
    target: &'a IrsConfig<Identity<M::Target>>,
    index: usize,
) -> Result<RoundConfig<'a, M>> {
    let zk = spec.mode.is_zk();
    let masks = zk
        .then(|| WitnessMaskConfig::for_code(source, usize::from(index != 0)))
        .transpose()?;
    if zk {
        WitnessMaskConfig::for_code(target, 1)?;
    }
    let ood = if zk {
        1
    } else {
        solve_t_ood(spec, source, target)?
    };
    let (sumcheck, switch) = round_bits(source, Some(target), ood, spec.mode)?;
    let mode = if zk {
        SumcheckMode::ZeroKnowledge {
            mask_length: SumcheckMaskLen::new(3),
        }
    } else {
        SumcheckMode::Standard
    };
    Ok(RoundConfig {
        index,
        masks,
        sumcheck: SumcheckConfig::new(
            source.vector_size(),
            grind_to_at(spec, sumcheck, "sumcheck")?,
            source.interleaving_depth().ilog2() as usize,
            mode,
        ),
        code_switch: CodeSwitchConfig::new(
            source,
            target,
            ood,
            grind_to_at(spec, switch.unwrap(), "code switch")?,
        ),
    })
}

pub(super) fn terminal<'a, F: Field>(
    spec: &SecurityParams,
    code: &'a IrsConfig<Identity<F>>,
    incoming: usize,
) -> Result<BasecaseConfig<'a, F>> {
    if spec.mode.is_zk() {
        WitnessMaskConfig::for_code(code, incoming)?;
    }
    let (bits, _) = round_bits(code, None, 1, spec.mode)?;
    let sumcheck = SumcheckConfig::new(
        code.vector_size(),
        grind_to_at(spec, bits, "final sumcheck")?,
        code.vector_size().ilog2() as usize,
        SumcheckMode::Standard,
    );
    let pow = grind_to_at(spec, Bits::new(code.rbr_queries()), "final queries")?;
    Ok(BasecaseConfig::new(code, sumcheck, pow))
}

fn padded_root<M: Embedding + Default>(spec: &SecurityParams, rate: u32) -> Result<RoundContext> {
    let mut source = RoundContext {
        size: spec.size,
        rate,
        folds: 0,
    };
    if spec.mode.is_zk() {
        while !mask_fits::<Identity<M::Target>>(spec, &source, 0)? {
            source.size = source
                .size
                .checked_mul(2)
                .ok_or(DeriveError("dimension overflow"))?;
        }
    }
    Ok(source)
}

fn round_layout<M: Embedding + Default>(
    spec: &SecurityParams,
    search: &SearchParams,
) -> Result<Vec<RoundContext>> {
    if search.folds.contains(&0) {
        return Err(DeriveError("folding factors must be positive"));
    }
    if search.rate == 0 || matches!(search.schedule, RateSchedule::Capped(0)) {
        return Err(DeriveError("inverse rates must be positive"));
    }
    let mut source = padded_root::<M>(spec, search.rate)?;
    // An oversized initial fold selects the basecase, as in the original layout.
    source.folds = u32::try_from(search.folds[0]).unwrap_or(u32::MAX);
    let mut layout = Vec::new();
    while let Some(remaining) = (source.size.ilog2() as usize).checked_sub(source.folds as usize) {
        let next_folding = search.folds[1];
        if !spec.mode.is_zk() && remaining < next_folding {
            break;
        }
        let mut target = RoundContext {
            size: 1usize << remaining,
            rate: search.schedule.step(source.rate, source.folds),
            folds: u32::try_from(next_folding).map_err(|_| DeriveError("dimension overflow"))?,
        };
        if spec.mode.is_zk() {
            let fits = if layout.is_empty() {
                mask_fits::<M>(spec, &source, 0)?
            } else {
                mask_fits::<Identity<M::Target>>(spec, &source, 1)?
            };
            let final_code = RoundContext { folds: 0, ..target };
            if !fits || !mask_fits::<Identity<M::Target>>(spec, &final_code, 1)? {
                break;
            }
            if remaining < next_folding || !mask_fits::<Identity<M::Target>>(spec, &target, 1)? {
                target.folds = 0;
            }
        }
        layout.push(source);
        source = target;
        if source.folds == 0 {
            break;
        }
    }
    source.folds = 0;
    layout.push(source);
    if let RateSchedule::Adaptive(knee_weight) = search.schedule {
        if layout.len() > 1 {
            let rates = adaptive_rates::plan_adaptive_rates::<M>(
                spec,
                knee_weight.0.into_inner(),
                &layout,
            )?;
            for (context, rate) in layout.iter_mut().skip(1).zip(rates) {
                context.rate = rate;
            }
        }
    }
    Ok(layout)
}

fn mask_fits<M: Embedding + Default>(
    spec: &SecurityParams,
    context: &RoundContext,
    incoming: usize,
) -> Result<bool> {
    match WitnessMaskConfig::for_code(&solve_irs::<M>(spec, context)?, incoming) {
        Ok(_) => Ok(true),
        Err(DeriveError("mask does not fit")) => Ok(false),
        Err(error) => Err(error),
    }
}

/// Standard WHIR repeats OOD samples to reach the full `spec.bits` target
/// analytically (with no PoW credit, since `code_switch` grinds after OOD answers).
pub(super) fn solve_t_ood<M: Embedding>(
    spec: &SecurityParams,
    source: &IrsConfig<M>,
    target: &IrsConfig<Identity<M::Target>>,
) -> Result<usize> {
    (1..=32)
        .find(|&t| standard_ood_bits(source, target, t) >= f64::from(spec.bits))
        .ok_or(DeriveError("OOD sample bound exceeds 32"))
}

/// Encode the supplied vector without appending randomness.
pub(super) fn solve_irs<M: Embedding + Default>(
    spec: &SecurityParams,
    ctx: &RoundContext,
) -> Result<IrsConfig<M>> {
    solve_with_num_vectors(spec, ctx, 1)
}

/// Encode equal-length vectors in one commitment with shared query paths.
pub(super) fn solve_with_num_vectors<M: Embedding + Default>(
    spec: &SecurityParams,
    ctx: &RoundContext,
    num_vectors: usize,
) -> Result<IrsConfig<M>> {
    let depth = 1_usize
        .checked_shl(ctx.folds)
        .ok_or(DeriveError("dimension overflow"))?;
    if ctx.size == 0 || !ctx.size.is_multiple_of(depth) {
        return Err(DeriveError("invalid code dimensions"));
    }
    let rate = rate(f64::from(ctx.rate));
    if rate == 0.0 {
        return Err(DeriveError("dimension overflow"));
    }
    // Zero-knowledge query steps sum two error terms; reserve half the error budget
    // for the in-domain term. No grinding credit is used for these IOP bounds.
    let security_target = if spec.mode.is_zk() {
        f64::from(spec.bits) + 1.0
    } else {
        f64::from(spec.bits.saturating_sub(spec.pow))
    };
    IrsConfig::try_new(IrsParams {
        security_target,
        decoding_regime: spec.regime,
        hash_id: spec.hash,
        num_vectors,
        vector_size: ctx.size,
        interleaving_depth: depth,
        rate,
    })
    .map_err(DeriveError::from)
}
