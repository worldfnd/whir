//! WHIR standard and zero-knowledge bounds from ProveKit §6.4 and Appendix A, pinned at 6605cf5242567e17899a26c27db829c7ce9eb478.
use std::f64::consts::LN_2;

use ark_ff::Field;

use super::{require, DecodingRegime, DeriveError, Mode, Params, Result};
use crate::{
    algebra::{
        embedding::{Embedding, Identity},
        fields::FieldWithSize,
    },
    bits::Bits,
    decoding::decoding_distance,
    protocols::{
        irs_commit::{Config as Irs, IrsMode},
        proof_of_work::Config as Pow,
    },
};
type Target<M> = Irs<Identity<<M as Embedding>::Target>>;

pub(super) const fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

fn bits(error: f64) -> Bits {
    Bits::new((-error).max(0.0))
}

/// Stable log2 sums and challenge domains preserve small-error precision.
pub(super) fn log2_sum(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let larger = a.max(b);
    larger + 2_f64.powf(a.min(b) - larger).ln_1p() / LN_2
}

pub(super) fn out_of_domain_bits(field: f64, n: usize) -> Result<f64> {
    let fraction = 2_f64.powf((n as f64).log2() - field);
    let exhausts = fraction >= 1.0;
    require(!exhausts, "code domain exhausts the challenge field")?;
    Ok(field + (-fraction).ln_1p() / LN_2)
}

/// §5.3 preserves degree; Appendix A requires delta/2 <= theta < 1-sqrt(1-delta).
pub(super) fn validate_zk_code<M: Embedding>(code: &Irs<M>, columns: Option<usize>) -> Result<()> {
    require(
        matches!(code.mode(), IrsMode::Standard) && code.regime() == DecodingRegime::Johnson,
        "zero-knowledge mode requires standard IRS encoding and Johnson decoding",
    )?;
    let rho = code.rate();
    let theta = 1.0 - 2_f64.powf(decoding_distance(code.regime(), rho));
    let distance = 1.0 - rho + 1.0 / code.codeword_length() as f64;
    require(
        !(theta < distance / 2.0 || theta >= 1.0 - (1.0 - distance).sqrt()),
        "invalid zero-knowledge proximity",
    )?;
    require(
        columns.is_none_or(|n| code.num_vectors() == n && code.interleaving_depth() == 1),
        "invalid zero-knowledge columns",
    )
}

/// Appendix A: L*((2/3)*L^4*rho+1)*n/Q; also bounds degree-one batching.
fn agreement<M: Embedding>(code: &Irs<M>) -> Bits {
    let list = code.list_size().log2();
    let factor = (2.0_f64 / 3.0).log2() + 4.0 * list + code.rate().log2();
    bits(
        list + log2_sum(factor, 0.0) + (code.codeword_length() as f64).log2()
            - M::Target::field_size_bits(),
    )
}

/// §6.4 queries: L²*m/(2*(Q-n))+(1-theta)^s; aggregation: L*s/Q.
pub(super) fn zk_query_error_bits<M: Embedding>(
    source: &Irs<M>,
    target: &Target<M>,
) -> Result<(Bits, Bits)> {
    validate_zk_code(source, None)?;
    validate_zk_code(target, None)?;
    require(
        source.num_vectors() == 1
            && target.num_vectors() == 1
            && source.message_length() == target.vector_size(),
        "invalid round dimensions",
    )?;
    let field = M::Target::field_size_bits();
    let list = target.list_size().log2();
    let outside = out_of_domain_bits(field, target.codeword_length())?;
    let deep = 2.0 * list - 1.0 + (target.vector_size() as f64).log2() - outside;
    Ok((
        bits(log2_sum(deep, -source.rbr_queries())),
        bits(list + (source.in_domain_samples() as f64).log2() - field),
    ))
}

/// Standard OOD list-separation bound (no PoW credit): `L*(L-1)/2 * ((m-1)/Q)^t`.
/// Returns `f64::INFINITY` when `L == 1` (`Unique`) or `m <= 1`.
pub(super) fn standard_ood_bits<M: Embedding>(
    source: &Irs<M>,
    target: &Target<M>,
    t: usize,
) -> f64 {
    let field = M::Target::field_size_bits();
    let list = target.list_size();
    t as f64 * (field - (source.message_length().saturating_sub(1) as f64).log2())
        - (list * (list - 1.0) / 2.0).log2()
}

/// Per-step sumcheck and optional post-OOD code-switch bounds. Final zero-knowledge sumcheck uses 2/Q.
pub(super) fn round_bits<M: Embedding>(
    source: &Irs<M>,
    target: Option<&Target<M>>,
    t: usize,
    mode: Mode,
) -> Result<(Bits, Option<Bits>)> {
    let field = M::Target::field_size_bits();
    let sumcheck = if mode.is_zk() {
        validate_zk_code(source, target.is_none().then_some(1))?;
        if target.is_some() {
            agreement(source)
        } else {
            Bits::new((field - 1.0).max(0.0))
        }
    } else {
        let identity = field - source.list_size().log2() - 1.0;
        Bits::new(source.rbr_soundness_fold_prox_gaps().min(identity).max(0.0))
    };
    let Some(target) = target else {
        return Ok((sumcheck, None));
    };
    let switch = if mode.is_zk() {
        let (queries, aggregation) = zk_query_error_bits(source, target)?;
        queries.min(aggregation)
    } else {
        let list = target.list_size();
        let count = source
            .in_domain_samples()
            .checked_mul(source.interleaving_depth())
            .and_then(|n| n.checked_add(t))
            .ok_or(DeriveError("query count overflow"))?;
        let combination = field - (count as f64).log2() - list.log2();
        Bits::new(source.rbr_queries().min(combination).max(0.0))
    };
    Ok((sumcheck, Some(switch)))
}

/// §6.4 [binding, final combination, final queries]; binding includes Frobenius error.
/// Errors: L*(L+1)*m/(2*(Q-1)), max(A_witness,A_masks), and summed query errors.
pub(super) fn final_bits<F: Field>(
    witness: &Irs<Identity<F>>,
    masks: &Irs<Identity<F>>,
) -> Result<(Bits, Bits, Bits)> {
    validate_zk_code(witness, Some(1))?;
    validate_zk_code(masks, Some(2))?;
    let list = masks.list_size();
    let binding = bits(
        list.log2() + (list + 1.0).log2() - 1.0 + (masks.message_length() as f64).log2()
            - out_of_domain_bits(F::field_size_bits(), 1)?,
    );
    Ok((
        binding,
        agreement(witness).min(agreement(masks)),
        bits(log2_sum(-witness.rbr_queries(), -masks.rbr_queries())),
    ))
}

/// Zero-knowledge mode gets no grinding credit. Tighten rounded thresholds before checking the budget.
pub(super) fn grind_to_at(spec: &Params, analytic: Bits, label: &'static str) -> Result<Pow> {
    let target = Bits::new(f64::from(spec.bits));
    if spec.mode.is_zk() {
        require(analytic >= target, label)?;
        return Ok(Pow::none());
    }
    let mut pow = Pow::grind_to(target, analytic, spec.hash).map_err(|_| DeriveError(label))?;
    if analytic + pow.difficulty() < target {
        pow.threshold = pow.threshold.saturating_sub(1);
    }
    require(pow.difficulty() <= Bits::new(f64::from(spec.pow)), label)?;
    Ok(pow)
}
