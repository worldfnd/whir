//! Prover work in seconds and proof size in bytes. Coefficients were fitted on an
//! Apple M3 Pro for Goldilocks³ and a 192-bit prime field, over 2^14 to 2^20 elements.

use std::{mem::size_of, ops::Add};

use ark_ff::{Field, PrimeField};

use super::{
    derive::{round, solve_irs, terminal},
    embedding_degree,
    masks::{checked_code, WitnessMaskConfig},
    RoundConfig, RoundContext, SecurityParams,
};
use crate::{
    algebra::embedding::{Embedding, Identity},
    protocols::{
        irs_commit::Config as IrsConfig,
        matrix_commit::Encodable,
        proof_of_work::Config as PowConfig,
        sumcheck::{Config as SumcheckConfig, SumcheckMode},
    },
};

const DIGEST_BYTES: f64 = 32.0;
const NONCE_BYTES: f64 = 8.0;
// Seconds per unit of work.
const ENCODED_BYTE: f64 = 3.04e-10;
const NTT_MUL: f64 = 9.4e-11;
const MERKLE_HASH: f64 = 1.17e-8;
const COMMIT: f64 = 3.8e-4;
const SUMCHECK_MUL: f64 = 4.6e-9;
const COVECTOR_MUL: f64 = 1.35e-9;
const MASK_BYTE: f64 = 1.65e-8;
const PROOF_BYTE: f64 = 2.78e-9;
const POW_HASH: f64 = 1.735e-8;
const SPLIT_BYTES: f64 = 131_072.0;
const MAX_SPEEDUP: f64 = 8.0;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cost {
    /// Work before the per-byte cost of writing the proof.
    pub(super) time: f64,
    pub(super) size: f64,
}

impl Add for Cost {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            time: self.time + other.time,
            size: self.size + other.size,
        }
    }
}

impl Cost {
    pub(super) fn score(self, weight: f64) -> f64 {
        let time = self.time + PROOF_BYTE * self.size;
        weight * time.log2() + (1.0 - weight) * self.size.log2()
    }
}

/// Relative cost of multiplying an `F` element by a base prime field element.
fn scalar_mul_cost<F: Field>() -> f64 {
    let limbs = F::BasePrimeField::MODULUS.as_ref().len() as f64;
    limbs.powi(2) * F::extension_degree() as f64
}

/// Serial-equivalent length of a loop over `length` elements of `F`.
fn parallel<F: Field>(length: usize) -> f64 {
    let length = length as f64;
    let tasks = (length * size_of::<F>() as f64 / SPLIT_BYTES)
        .max(1.0)
        .log2()
        .ceil();
    length / tasks.exp2().min(MAX_SPEEDUP)
}

/// Expected sibling hashes in a deduplicated multiproof of `queries` uniform leaves.
fn siblings(leaves: usize, queries: usize) -> f64 {
    if queries == 0 {
        return 0.0;
    }
    // Only real leaves can be sampled. Each layer has at most one partial subtree.
    let hit = |count: usize| {
        let p = count as f64 / leaves as f64;
        -((queries as f64) * (-p).ln_1p()).exp_m1()
    };
    let mut children = leaves as f64 * hit(1);
    let mut total = 0.0;
    let mut width = 1;
    while width < leaves {
        width *= 2;
        let parents = (leaves / width) as f64 * hit(width.min(leaves)) + hit(leaves % width);
        // Each touched parent needs both children. Send only the missing ones.
        total += 2.0 * parents - children;
        children = parents;
    }
    total
}

pub(super) fn commit_cost<M: Embedding>(code: &IrsConfig<M>) -> Cost {
    let rows = code.codeword_length() as f64;
    let symbols = rows * code.num_messages() as f64;
    // Each coset is one message-length NTT.
    let layers = (code.message_length().next_power_of_two() as f64).log2();
    Cost {
        time: symbols
            * (ENCODED_BYTE * M::Source::encoded_size() as f64
                + NTT_MUL * layers * scalar_mul_cost::<M::Source>())
            + MERKLE_HASH * (rows + code.codeword_length().next_power_of_two() as f64 - 1.0)
            + COMMIT,
        size: DIGEST_BYTES,
    }
}

fn open_size<M: Embedding>(code: &IrsConfig<M>, witnesses: usize) -> f64 {
    let symbols = code.in_domain_samples() as f64 * code.num_cols() as f64 * witnesses as f64;
    symbols * M::Source::encoded_size() as f64
        + witnesses as f64
            * DIGEST_BYTES
            * siblings(code.codeword_length(), code.in_domain_samples())
}

fn pow_cost(pow: PowConfig, count: usize) -> Cost {
    let bits = f64::from(pow.difficulty());
    if bits <= 0.0 {
        return Cost::default();
    }
    Cost {
        time: count as f64 * POW_HASH * bits.exp2(),
        size: count as f64 * NONCE_BYTES,
    }
}

/// Sumcheck over a vector of `M::Source`. The first fold moves it to `M::Target`.
fn sumcheck_cost<M: Embedding>(sumcheck: &SumcheckConfig<M::Target>) -> Cost {
    let rounds = sumcheck.num_rounds();
    let work: f64 = (0..rounds)
        .map(|round| {
            let degree = if round == 0 {
                M::Source::extension_degree()
            } else {
                M::Target::extension_degree()
            };
            parallel::<M::Target>(sumcheck.initial_size() >> round) * degree as f64
        })
        .sum();
    // The linear coefficient is implicit. Masked blocks also send an initial sum.
    let elements = match sumcheck.mode() {
        SumcheckMode::Standard => 2 * rounds,
        SumcheckMode::ZeroKnowledge { mask_length } => {
            rounds * (mask_length.get() - 1) + usize::from(rounds > 0)
        }
    };
    pow_cost(sumcheck.round_pow(), rounds)
        + Cost {
            time: SUMCHECK_MUL * work * scalar_mul_cost::<M::Target>(),
            size: elements as f64 * M::Target::encoded_size() as f64,
        }
}

pub(super) fn round_cost<M: Embedding + Default>(
    spec: &SecurityParams,
    source: &RoundContext,
    target: &RoundContext,
    index: usize,
) -> Option<(Cost, usize)> {
    let source = solve_irs::<M>(spec, source).ok()?;
    let target = solve_irs(spec, target).ok()?;
    let round = round(spec, &source, &target, index).ok()?;
    let masks = round.masks.map_or(Some(0), |mask| {
        mask.num_coefficients()
            .ok()?
            .checked_add(2 * round.sumcheck.num_rounds() + 1)
    })?;
    Some((switch_cost(&round), masks))
}

fn switch_cost<M: Embedding>(round: &RoundConfig<'_, M>) -> Cost {
    let source = round.code_switch.source();
    let ood = round.code_switch.out_domain_samples();
    let points = (ood + source.in_domain_samples()) as f64;
    commit_cost(round.code_switch.target())
        + sumcheck_cost::<M>(&round.sumcheck)
        + pow_cost(round.code_switch.pow(), 1)
        + Cost {
            time: COVECTOR_MUL
                * points
                * parallel::<M::Target>(source.message_length())
                * scalar_mul_cost::<M::Target>(),
            size: ood as f64 * M::Target::encoded_size() as f64 + open_size(source, 1),
        }
}

pub(super) fn terminal_cost<F: Field>(
    spec: &SecurityParams,
    context: &RoundContext,
    incoming: bool,
    masks: usize,
    degree: Option<usize>,
) -> Option<Cost> {
    let code = solve_irs::<Identity<F>>(spec, context).ok()?;
    let basecase = terminal(spec, &code, usize::from(incoming)).ok()?;
    let message = code.vector_size() as f64 * F::encoded_size() as f64;
    let cost = sumcheck_cost::<Identity<F>>(basecase.sumcheck()) + pow_cost(basecase.pow(), 1);
    if !spec.mode.is_zk() {
        return Some(
            cost + Cost {
                time: 0.0,
                size: message + open_size(&code, 1),
            },
        );
    }
    let payload = masks.checked_add(
        WitnessMaskConfig::for_code(&code, usize::from(incoming))
            .and_then(WitnessMaskConfig::num_coefficients)
            .ok()?,
    )?;
    let degree = if incoming { degree? } else { 1 };
    let masks = checked_code(spec, payload, degree, &code).ok()?;
    let mask_bytes = masks.vector_size() as f64 * F::encoded_size() as f64;
    // Two binding evaluations, the blind sum and three blind binding values.
    let binding_and_blinding = 6.0 * F::encoded_size() as f64;
    Some(
        cost + commit_cost(&code)
            + commit_cost(&masks)
            + Cost {
                time: MASK_BYTE * mask_bytes,
                size: message
                    + binding_and_blinding
                    + mask_bytes
                    + open_size(&code, 2)
                    + open_size(&masks, 1),
            },
    )
}

/// Cost of a complete layout, composed from the same steps the search uses.
pub(super) fn layout_cost<M: Embedding + Default>(
    spec: &SecurityParams,
    layout: &[RoundContext],
) -> Option<Cost> {
    let degree = embedding_degree::<M>().ok();
    let (last, rounds) = layout.split_last()?;
    let Some((root, _)) = rounds.split_first() else {
        let code = solve_irs::<Identity<M::Target>>(spec, last).ok()?;
        return Some(
            commit_cost(&code) + terminal_cost::<M::Target>(spec, last, false, 0, degree)?,
        );
    };
    let (mut cost, mut masks) = round_cost::<M>(spec, root, &layout[1], 0)?;
    cost = cost + commit_cost(&solve_irs::<M>(spec, root).ok()?);
    for (index, pair) in layout.windows(2).enumerate().skip(1) {
        let (step, extra) = round_cost::<Identity<M::Target>>(spec, &pair[0], &pair[1], index)?;
        cost = cost + step;
        masks = masks.checked_add(extra)?;
    }
    Some(cost + terminal_cost::<M::Target>(spec, last, true, masks, degree)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algebra::{
            embedding::Basefield,
            fields::{Field64, Field64_2},
            linear_form::MultilinearExtension,
        },
        bits::Bits,
        buffer::{Buffer, BufferMath},
        decoding::DecodingRegime,
        hash::BLAKE3,
        protocols::{
            irs_commit::IrsParams,
            merkle_tree::{layers_for_size, opening_sibling_indices},
            sumcheck::SumcheckMaskLen,
        },
        test_utils::assert_close,
        transcript::{codecs::Empty, DomainSeparator, ProverState},
        whir::params::{derive::round_layout, Mode, Params, ProtocolConfig, RateSchedule},
    };

    #[test]
    fn expected_siblings_match_all_query_pairs() {
        for leaves in 1..=9 {
            let layers = layers_for_size(leaves);
            let mut total = 0;
            for i in 0..leaves {
                for j in 0..leaves {
                    total += opening_sibling_indices(leaves, layers, &[i, j]).len();
                }
            }
            let expected = total as f64 / (leaves * leaves) as f64;
            assert_close(siblings(leaves, 2), expected);
        }
    }

    #[test]
    fn shared_columns_use_one_merkle_path_per_root() {
        let code = IrsConfig::<Identity<Field64_2>>::new(IrsParams {
            security_target: 1.0,
            decoding_regime: DecodingRegime::Johnson,
            hash_id: BLAKE3,
            num_vectors: 2,
            vector_size: 16,
            interleaving_depth: 4,
            rate: 0.125,
        });
        assert_eq!(code.in_domain_samples(), 1);
        let ds = DomainSeparator::protocol(&code).instance(&Empty);
        let mut ps = ProverState::new_std(&ds);
        let left = code.commit(&mut ps, &[&Buffer::ones(16), &Buffer::zeros(16)]);
        let right = code.commit(&mut ps, &[&Buffer::zeros(16), &Buffer::ones(16)]);
        let _ = code.open(&mut ps, &[&left, &right]);
        let proof = ps.proof();
        assert_close(
            2.0 * commit_cost(&code).size,
            proof.narg_string.len() as f64,
        );
        assert_close(open_size(&code, 2), proof.hints.len() as f64);
    }

    #[test]
    fn sumcheck_size_includes_mask_sum_and_grinding_nonces() {
        type M = Identity<Field64_2>;
        let pow = PowConfig::grind_to(Bits::new(2.0), Bits::new(0.0), BLAKE3).unwrap();
        let mode = SumcheckMode::ZeroKnowledge {
            mask_length: SumcheckMaskLen::new(3),
        };
        let config = SumcheckConfig::new(8, pow, 2, mode);
        let ds = DomainSeparator::protocol(&config).instance(&Empty);
        let mut ps = ProverState::new_std(&ds);
        let mut sum = Field64_2::from(0u64);
        let masks = [Field64_2::from(1u64); 6];
        let _ = config.prove(
            &mut ps,
            &M::default(),
            Buffer::zeros(8),
            &mut Buffer::ones(8),
            &mut sum,
            &masks,
        );
        assert_close(
            sumcheck_cost::<M>(&config).size,
            ps.proof().narg_string.len() as f64,
        );
    }
    #[test]
    fn zk_size_matches_serialized_messages_without_opening_hints() {
        type M = Basefield<Field64_2>;
        for size in [64usize, 4096] {
            let spec = Params {
                mode: Mode::ZeroKnowledge,
                regime: DecodingRegime::Johnson,
                bits: 80,
                pow: 0,
                hash: BLAKE3,
                size,
                rate: 2,
                folds: [2, 2],
                schedule: RateSchedule::Stepping,
            };
            let (security, search) = spec.split();
            let layout = round_layout::<M>(&security, &search).unwrap();
            let config = ProtocolConfig::<M>::derive(spec).unwrap();
            let ds = DomainSeparator::protocol(&config)
                .session(&"ZK proof size")
                .instance(&Empty);
            let mut ps = ProverState::new_std(&ds);
            let witness = Buffer::from(vec![Field64::from(1u64); size].as_slice());
            let committed = config.commit(&mut ps, witness);
            let point = vec![Field64_2::from(7u64); size.ilog2() as usize];
            let form = MultilinearExtension::new(point);
            let _ = config.prove(&mut ps, committed, &[&form], &[Field64_2::from(1u64)]);

            // Only the hints vary with the sampled Merkle paths.
            let mut hints = open_size(config.final_commit(), 2)
                + open_size(&config.joint_masks().unwrap().commit, 1);
            if let Some(first) = config.first_round() {
                hints += open_size(first.code_switch.source(), 1);
            }
            for round in config.tail_rounds() {
                hints += open_size(round.code_switch.source(), 1);
            }
            let messages = layout_cost::<M>(&security, &layout).unwrap().size - hints;
            assert!((messages - ps.proof().narg_string.len() as f64).abs() < 1e-8);
        }
    }
}
