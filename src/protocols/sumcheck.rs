//! Quadratic sumcheck protocol.

use std::{any::Any, fmt};

use ark_ff::Field;
use serde::{Deserialize, Serialize};
#[cfg(feature = "tracing")]
use tracing::instrument;

use crate::{
    algebra::{embedding::Embedding, univariate_evaluate},
    buffer::{Buffer, BufferMath, BufferOps},
    protocols::proof_of_work,
    transcript::{
        Codec, DuplexSpongeInit, DuplexSpongeInterface, ProverState, VerificationResult,
        VerifierMessage, VerifierState,
    },
    type_info::Type,
    utils::chunks_exact_or_empty,
};

/// Output from the sumcheck protocol (shared by prover and verifier).
#[must_use]
pub struct SumcheckOpening<F: Field> {
    pub round_challenges: Vec<F>,
    pub mask_rlc: F,
}

/// ZK sumcheck mask polynomial dimension.
///
/// Validated at construction to be at least `MIN = 3` — the round polynomial
/// has 3 coefficients (degree-2), so the mask must have at least as many to
/// hide it. Lemma 6.4 itself only requires `ℓ_zk ≥ 2`; the `3` floor is a
/// WHIR design choice tied to the degree-2 round polynomial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "usize")]
pub struct SumcheckMaskLen(usize);

impl TryFrom<usize> for SumcheckMaskLen {
    type Error = &'static str;

    fn try_from(n: usize) -> Result<Self, Self::Error> {
        (n >= Self::MIN)
            .then_some(Self(n))
            .ok_or("sumcheck mask length below minimum")
    }
}

impl SumcheckMaskLen {
    pub const MIN: usize = 3;

    pub const fn new(n: usize) -> Self {
        assert!(n >= Self::MIN);
        Self(n)
    }

    pub const fn get(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SumcheckMode {
    Standard,
    ZeroKnowledge { mask_length: SumcheckMaskLen },
}

#[must_use]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Config<F>
where
    F: Field,
{
    field: Type<F>,
    initial_size: usize,
    round_pow: proof_of_work::Config,
    num_rounds: usize,
    mode: SumcheckMode,
}

impl<F: Field> Config<F> {
    pub fn new(
        initial_size: usize,
        round_pow: proof_of_work::Config,
        num_rounds: usize,
        mode: SumcheckMode,
    ) -> Self {
        assert!(num_rounds == 0 || initial_size.next_power_of_two() >= 1 << num_rounds);
        // `SumcheckMaskLen::new` already enforces the ≥ 3 floor at construction;
        // here we only need the field-characteristic precondition from Lemma 6.4.
        if matches!(mode, SumcheckMode::ZeroKnowledge { .. }) {
            assert!(
                !F::ONE.double().is_zero(),
                "ZK sumcheck requires char(F) ≠ 2"
            );
        }
        Self {
            field: Type::new(),
            initial_size,
            round_pow,
            num_rounds,
            mode,
        }
    }

    pub const fn initial_size(&self) -> usize {
        self.initial_size
    }

    pub const fn round_pow(&self) -> proof_of_work::Config {
        self.round_pow
    }

    pub const fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    pub const fn mode(&self) -> &SumcheckMode {
        &self.mode
    }

    const fn mask_length(&self) -> usize {
        match &self.mode {
            SumcheckMode::Standard => 0,
            SumcheckMode::ZeroKnowledge { mask_length } => mask_length.get(),
        }
    }

    pub fn final_size(&self) -> usize {
        assert!(
            self.num_rounds == 0 || self.initial_size.next_power_of_two() >= 1 << self.num_rounds
        );
        if self.initial_size == 0 || self.num_rounds == 0 {
            self.initial_size
        } else {
            self.initial_size.next_power_of_two() >> self.num_rounds
        }
    }

    /// Runs the quadratic sumcheck protocol as configured.
    ///
    /// It reduces a claim of the form `dot(a, b) == sum` to an exponentially
    /// smaller claim `dot(a', b') == sum'`, returning the folded `a'` (with
    /// `b` folded in place).
    ///
    /// `a` lives in the embedding's source field, `b` (and the transcript) in
    /// its target field `F`; pass `&Identity::new()` when both coincide. `a`
    /// stays in the source field until the first fold lifts it into the target
    /// field, so the first round's polynomial and fold run as source × target
    /// products. When the fields coincide the first fold happens in place, so
    /// no second buffer is held alongside `a`. The transcript is bit-identical
    /// to lifting `a` up front (the embedding is a ring homomorphism).
    ///
    /// This function:
    /// - Samples random values to progressively reduce the polynomial.
    /// - Applies proof-of-work grinding if required.
    /// - Returns the sampled folding randomness values used in each reduction step.
    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub fn prove<M, H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        embedding: &M,
        a: Buffer<M::Source>,
        b: &mut Buffer<F>,
        sum: &mut F,
        masks: &[F],
    ) -> (Buffer<F>, SumcheckOpening<F>)
    where
        M: Embedding<Target = F>,
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        F: Codec,
    {
        self.prove_with_carried_sum(prover_state, embedding, a, b, sum, masks, F::ZERO)
    }

    /// Reduce `dot(a, b) + carried_sum` while retaining the carried contribution.
    ///
    /// On entry, `sum` is the dot product alone; the verifier must start with
    /// `sum + carried_sum`. On exit, `sum` is the complete claim:
    /// `mask_rlc * (dot(a', b') + carried_sum / 2^num_rounds)` plus the sum
    /// of the mask polynomials evaluated at their round challenges.
    /// With no rounds, the output is the input dot product plus `carried_sum`.
    ///
    /// The carried contribution enters each round polynomial's constant term.
    /// It is not sent separately. Passing zero preserves [`Self::prove`]'s transcript.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub fn prove_with_carried_sum<M, H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        embedding: &M,
        a: Buffer<M::Source>,
        b: &mut Buffer<F>,
        sum: &mut F,
        masks: &[F],
        carried_sum: F,
    ) -> (Buffer<F>, SumcheckOpening<F>)
    where
        M: Embedding<Target = F>,
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        F: Codec,
    {
        assert!(
            self.num_rounds == 0 || self.initial_size.next_power_of_two() >= 1 << self.num_rounds
        );
        assert_eq!(a.len(), self.initial_size);
        assert_eq!(b.len(), self.initial_size);
        debug_assert_eq!(a.mixed_dot(embedding, b), *sum);
        assert_eq!(masks.len(), self.num_rounds * self.mask_length());
        let half = F::BasePrimeField::ONE / F::BasePrimeField::from(2);
        let polynomial_len = self.mask_length().max(3);

        // First fold: `a` crosses from the source to the target field. When
        // the fields coincide (`Identity`) fold in place; only a genuine
        // base → ext crossing allocates the target buffer while the source
        // one is still alive.
        let first_fold = |a: Buffer<M::Source>, w: F| -> Buffer<F> {
            match same_field_buffer::<M>(a) {
                Ok(mut same_field) => {
                    same_field.fold(w);
                    same_field
                }
                Err(a) => a.mixed_fold(embedding, w),
            }
        };

        let (mut mask_sum, mask_rlc) = self.maybe_send_initial_mask_sum(prover_state, masks);
        // Each Boolean sum counts a constant twice, so the recurrence below
        // halves this contribution on every fold without changing the dot sum.
        mask_sum += mask_rlc * carried_sum;

        let mut univariate = Vec::with_capacity(polynomial_len);
        let mut round_challenges = Vec::with_capacity(self.num_rounds);
        let mut prev_round_challenge = None;
        // `a` remains in the source field until the first fold consumes it;
        // `a_folded` holds the target-field buffer from then on.
        let mut a = Some(a);
        let mut a_folded: Option<Buffer<F>> = None;
        for (round, mask) in
            chunks_exact_or_empty(masks, self.mask_length(), self.num_rounds).enumerate()
        {
            // Fold and compute sumcheck polynomial in one pass.
            let (c0, c2) = if let Some(folded) = a_folded.as_mut() {
                let w = prev_round_challenge.expect("folded buffer implies a prior challenge");
                folded.fold_pair_sumcheck_polynomial(b, w)
            } else if let Some(w) = prev_round_challenge {
                let folded = first_fold(a.take().expect("source buffer consumed once"), w);
                b.fold(w);
                let coefficients = folded.sumcheck_polynomial(b);
                a_folded = Some(folded);
                coefficients
            } else {
                let a = a
                    .as_ref()
                    .expect("source buffer available before the first fold");
                a.mixed_sumcheck_polynomial(embedding, b)
            };
            let c1 = *sum - c0.double() - c2;

            // With no masks or carried sum, this reduces to `[c0, c1, c2]`.
            univariate.clear();
            univariate.resize(polynomial_len, F::ZERO);
            let sum_multiple =
                F::BasePrimeField::from(1u64 << self.num_rounds.saturating_sub(round + 1));
            for (u, m) in univariate.iter_mut().zip(mask.iter()) {
                *u = m.mul_by_base_prime_field(&sum_multiple);
            }
            univariate[0] += (mask_sum - eval_01(mask).mul_by_base_prime_field(&sum_multiple))
                .mul_by_base_prime_field(&half);
            univariate[0] += mask_rlc * c0;
            univariate[1] += mask_rlc * c1;
            univariate[2] += mask_rlc * c2;

            prover_state.prover_message(&univariate[0]);
            prover_state.prover_messages(&univariate[2..]);

            // Receive the random evaluation point and update the sum.
            self.round_pow.prove(prover_state);
            let r = prover_state.verifier_message::<F>();
            round_challenges.push(r);
            *sum = (c2 * r + c1) * r + c0;

            mask_sum = univariate_evaluate(&univariate, r) - mask_rlc * *sum;
            prev_round_challenge = Some(r);
        }
        // Final fold of the inputs (no polynomial computation).
        let a_folded = match (a_folded, prev_round_challenge) {
            (Some(mut folded), Some(w)) => {
                folded.fold_pair(b, w);
                folded
            }
            (None, Some(w)) => {
                // Single-round case: the only fold is the source → target one.
                let folded = first_fold(a.take().expect("source buffer consumed once"), w);
                b.fold(w);
                folded
            }
            // No rounds: nothing folds, but the caller still expects a
            // target-field buffer. Keep the lift on the selected backend.
            (None, None) => {
                let a = a.take().expect("source buffer consumed once");
                a.mixed_lift(embedding)
            }
            (Some(_), None) => unreachable!("folded buffer implies a prior challenge"),
        };

        *sum = mask_sum + mask_rlc * *sum;
        (
            a_folded,
            SumcheckOpening {
                round_challenges,
                mask_rlc,
            },
        )
    }

    fn maybe_send_initial_mask_sum<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        masks: &[F],
    ) -> (F, F)
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        F: Codec,
    {
        match &self.mode {
            SumcheckMode::Standard => (F::ZERO, F::ONE),
            SumcheckMode::ZeroKnowledge { mask_length } => {
                if self.num_rounds == 0 {
                    return (F::ZERO, F::ONE);
                }
                let sum_multiple =
                    F::BasePrimeField::from(1u64 << self.num_rounds.saturating_sub(1));
                let mask_sum = masks
                    .chunks_exact(mask_length.get())
                    .map(eval_01)
                    .sum::<F>()
                    .mul_by_base_prime_field(&sum_multiple);
                prover_state.prover_message(&mask_sum);
                let mask_rlc = prover_state.verifier_message();
                (mask_sum, mask_rlc)
            }
        }
    }

    #[cfg_attr(feature = "tracing", instrument(skip_all))]
    pub fn verify<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        sum: &mut F,
    ) -> VerificationResult<SumcheckOpening<F>>
    where
        H: DuplexSpongeInterface<U = u8>,
        F: Codec,
    {
        assert!(
            self.num_rounds == 0 || self.initial_size.next_power_of_two() >= 1 << self.num_rounds
        );

        let mask_rlc = self.maybe_receive_initial_mask_sum(verifier_state, sum)?;

        let mut univariate = vec![F::ZERO; self.mask_length().max(3)];
        let mut round_challenges = Vec::with_capacity(self.num_rounds);
        for _ in 0..self.num_rounds {
            // Receive all but linear coefficient.
            univariate[0] = verifier_state.prover_message()?;
            for c in &mut univariate[2..] {
                *c = verifier_state.prover_message()?;
            }

            // Derive linear coefficient from relation `univariate(0) + univariate(1) = sum`.
            univariate[1] = *sum - univariate[0].double() - univariate[2..].iter().sum::<F>();

            // Check proof of work (if any).
            self.round_pow.verify(verifier_state)?;

            // Receive the random evaluation point.
            let round_challenge = verifier_state.verifier_message::<F>();
            round_challenges.push(round_challenge);

            // Update the sum.
            *sum = univariate_evaluate(&univariate, round_challenge);
        }
        Ok(SumcheckOpening {
            round_challenges,
            mask_rlc,
        })
    }

    fn maybe_receive_initial_mask_sum<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        sum: &mut F,
    ) -> VerificationResult<F>
    where
        H: DuplexSpongeInterface<U = u8>,
        F: Codec,
    {
        match &self.mode {
            SumcheckMode::Standard => Ok(F::ONE),
            SumcheckMode::ZeroKnowledge { .. } => {
                if self.num_rounds == 0 {
                    return Ok(F::ONE);
                }
                let mask_sum: F = verifier_state.prover_message()?;
                let mask_rlc = verifier_state.verifier_message();
                *sum = mask_sum + mask_rlc * *sum;
                Ok(mask_rlc)
            }
        }
    }
}

impl<F: Field> fmt::Display for Config<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode_str = match &self.mode {
            SumcheckMode::Standard => "standard".to_string(),
            SumcheckMode::ZeroKnowledge { mask_length } => {
                format!("zk ℓ_zk={}", mask_length.get())
            }
        };
        write!(
            f,
            "size {} rounds {} pow {:.2} {}",
            self.initial_size,
            self.num_rounds,
            self.round_pow.difficulty(),
            mode_str,
        )
    }
}

// Evaluated a univariate as p(0) + p(1)
/// If the embedding's source and target fields coincide (e.g. `Identity`),
/// recover the source buffer as a target-field buffer without copying;
/// otherwise hand the buffer back.
fn same_field_buffer<M: Embedding>(
    a: Buffer<M::Source>,
) -> Result<Buffer<M::Target>, Buffer<M::Source>> {
    match (Box::new(a) as Box<dyn Any>).downcast::<Buffer<M::Target>>() {
        Ok(same_field) => Ok(*same_field),
        Err(a) => Err(*a.downcast::<Buffer<M::Source>>().expect("roundtrip")),
    }
}

fn eval_01<F: Field>(coefficients: &[F]) -> F {
    if coefficients.is_empty() {
        return F::ZERO;
    }
    coefficients[0] + coefficients.iter().sum::<F>()
}

#[cfg(test)]
mod tests {
    use ark_ff::AdditiveGroup;
    use ark_std::rand::{
        distributions::{Distribution, Standard},
        rngs::StdRng,
        SeedableRng,
    };
    use proptest::{prelude::Just, prop_oneof, proptest, strategy::Strategy};
    #[cfg(feature = "tracing")]
    use tracing::instrument;

    use super::*;
    use crate::{
        algebra::{
            dot,
            embedding::Identity,
            fields::{self, Field64},
            multilinear_extend, random_vector,
        },
        buffer::Buffer,
        transcript::{codecs::U64, DomainSeparator},
    };

    impl<F: Field + 'static> Config<F>
    where
        Standard: Distribution<F>,
    {
        pub fn arbitrary() -> impl Strategy<Value = Self> {
            let mode_strategy = prop_oneof![
                3 => Just(SumcheckMode::Standard),
                7 => (3_usize..20).prop_map(|n| SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(n),
                }),
            ];
            (0_usize..(1 << 12), 0_usize..12, mode_strategy).prop_map(
                |(initial_size, num_rounds, mode)| {
                    let num_rounds =
                        num_rounds.min(initial_size.next_power_of_two().trailing_zeros() as usize);
                    Self::new(
                        initial_size,
                        proof_of_work::Config::none(),
                        num_rounds,
                        mode,
                    )
                },
            )
        }
    }

    #[cfg_attr(feature = "tracing", instrument)]
    fn test_config<F>(seed: u64, config: &Config<F>)
    where
        F: Field + Codec + 'static,
        Standard: Distribution<F>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let carried_sum = random_vector(&mut rng, 1)[0];
        for carried_sum in [F::ZERO, F::from(7), carried_sum] {
            test_config_with_carried_sum(seed, config, carried_sum);
        }
    }

    fn test_config_with_carried_sum<F>(seed: u64, config: &Config<F>, carried_sum: F)
    where
        F: Field + Codec + 'static,
        Standard: Distribution<F>,
    {
        // Pseudo-random Instance
        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut rng = StdRng::seed_from_u64(seed);
        let initial_vector = random_vector(&mut rng, config.initial_size);
        let initial_covector = random_vector(&mut rng, config.initial_size);
        let initial_sum = dot(&initial_vector, &initial_covector);
        let masks = random_vector(&mut rng, config.mask_length() * config.num_rounds);

        // Prover
        let vector = Buffer::from(initial_vector.as_slice());
        let mut covector = Buffer::from(initial_covector.as_slice());
        let mut sum = initial_sum;
        let mut prover_state = ProverState::new_std(&ds);
        let (
            vector,
            SumcheckOpening {
                round_challenges: point,
                mask_rlc,
            },
        ) = config.prove_with_carried_sum(
            &mut prover_state,
            &Identity::new(),
            vector,
            &mut covector,
            &mut sum,
            &masks,
            carried_sum,
        );
        assert_eq!(vector.len(), config.final_size());
        assert_eq!(covector.len(), config.final_size());
        if config.final_size() == 1 {
            assert_eq!(
                multilinear_extend(&initial_vector, &point),
                vector.to_slice()[0]
            );
            assert_eq!(
                multilinear_extend(&initial_covector, &point),
                covector.to_slice()[0]
            );
        } else {
            // TODO: Check correct folding.
        }

        let expected_mask_sum: F =
            chunks_exact_or_empty(&masks, config.mask_length(), config.num_rounds)
                .zip(&point)
                .map(|(m, x)| univariate_evaluate(m, *x))
                .sum();
        assert_eq!(
            sum,
            expected_mask_sum
                + mask_rlc
                    * (dot(vector.to_slice(), covector.to_slice())
                        + carried_sum / F::from(2).pow([config.num_rounds as u64]))
        );

        let proof = prover_state.proof();

        if carried_sum.is_zero() {
            let mut original_state = ProverState::new_std(&ds);
            let mut original_covector = Buffer::from(initial_covector.as_slice());
            let mut original_sum = initial_sum;
            let (original_vector, _) = config.prove(
                &mut original_state,
                &Identity::new(),
                Buffer::from(initial_vector.as_slice()),
                &mut original_covector,
                &mut original_sum,
                &masks,
            );
            assert_eq!(original_state.proof(), proof);
            assert_eq!(original_vector, vector);
            assert_eq!(original_covector, covector);
            assert_eq!(original_sum, sum);
        }

        // Verifier
        let mut verifier_sum = initial_sum + carried_sum;
        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let SumcheckOpening {
            round_challenges: verifier_point,
            mask_rlc: verifier_mask_rlc,
        } = config
            .verify(&mut verifier_state, &mut verifier_sum)
            .unwrap();
        assert_eq!(verifier_point, point);
        assert_eq!(verifier_mask_rlc, mask_rlc);
        assert_eq!(verifier_sum, sum);
        verifier_state.check_eof().unwrap();

        // Standard path: mask_rlc defaults to ONE (no combination randomness sampled).
        if matches!(config.mode, SumcheckMode::Standard) || config.num_rounds == 0 {
            assert_eq!(mask_rlc, F::ONE);
        }
    }

    fn test<F: Field + Codec + 'static>()
    where
        Standard: Distribution<F>,
    {
        crate::test_utils::init();
        proptest!(|(seed: u64, config in Config::arbitrary())| {
            test_config(seed, &config);
        });
    }

    /// The delayed lift's core claim: proving with a source-field `a` through
    /// a real embedding is byte-identical (proof and outputs) to lifting `a`
    /// up front and proving through `Identity`.
    #[test]
    fn mixed_prove_matches_lifted_transcript() {
        use crate::algebra::{embedding::Basefield, fields::Field64_3, lift};
        crate::test_utils::init();
        let embedding = Basefield::<Field64_3>::new();
        proptest!(|(seed: u64, config in Config::<Field64_3>::arbitrary())| {
            let instance = U64(seed);
            let ds = DomainSeparator::protocol(&config)
                .session(&format!("Mixed vs lifted at {}:{}", file!(), line!()))
                .instance(&instance);
            let mut rng = StdRng::seed_from_u64(seed);
            let a_source: Vec<Field64> = random_vector(&mut rng, config.initial_size);
            let covector: Vec<Field64_3> = random_vector(&mut rng, config.initial_size);
            let masks: Vec<Field64_3> =
                random_vector(&mut rng, config.mask_length() * config.num_rounds);
            let a_lifted = lift(&embedding, &a_source);
            let initial_sum = dot(&a_lifted, &covector);
            let carried_sum = random_vector(&mut rng, 1)[0];

            let run = |mixed: bool, carried_sum: Field64_3| {
                let mut b = Buffer::from(covector.as_slice());
                let mut sum = initial_sum;
                let mut prover_state = ProverState::new_std(&ds);
                let (folded, opening) = if mixed {
                    config.prove_with_carried_sum(
                        &mut prover_state,
                        &embedding,
                        Buffer::from(a_source.as_slice()),
                        &mut b,
                        &mut sum,
                        &masks,
                        carried_sum,
                    )
                } else {
                    config.prove_with_carried_sum(
                        &mut prover_state,
                        &Identity::new(),
                        Buffer::from(a_lifted.as_slice()),
                        &mut b,
                        &mut sum,
                        &masks,
                        carried_sum,
                    )
                };
                let mask_sum: Field64_3 = chunks_exact_or_empty(
                    &masks, config.mask_length(), config.num_rounds,
                )
                .zip(&opening.round_challenges)
                .map(|(mask, &challenge)| univariate_evaluate(mask, challenge))
                .sum();
                assert_eq!(sum, mask_sum + opening.mask_rlc * (
                    folded.dot(&b)
                    + carried_sum / Field64_3::from(2).pow([config.num_rounds as u64])
                ));
                (
                    prover_state.proof(),
                    folded.into_vec(),
                    b.into_vec(),
                    sum,
                    opening.round_challenges,
                    opening.mask_rlc,
                )
            };
            for carried_sum in [Field64_3::ZERO, carried_sum] {
                assert_eq!(run(true, carried_sum), run(false, carried_sum));
            }
        });
    }

    #[test]
    fn carried_sum_with_no_rounds() {
        for size in [0, 1, 3] {
            for mode in [
                SumcheckMode::Standard,
                SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(3),
                },
            ] {
                test_config(
                    0,
                    &Config::<Field64>::new(size, proof_of_work::Config::none(), 0, mode),
                );
            }
        }
    }

    #[test]
    fn carries_mask_contributions_between_sumchecks() {
        let configs = [(16, 2), (4, 1)].map(|(size, rounds)| {
            Config::<Field64>::new(
                size,
                proof_of_work::Config::none(),
                rounds,
                SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(3),
                },
            )
        });
        let ds = DomainSeparator::protocol(&configs).instance(&U64(0));
        let mut rng = StdRng::seed_from_u64(17);
        let mut vector = Buffer::<Field64>::random(&mut rng, 16);
        let mut covector = Buffer::<Field64>::random(&mut rng, 16);
        let mut carried_sum = Field64::from(7);
        let initial_claim = vector.dot(&covector) + carried_sum;
        let mut ps = ProverState::new_std(&ds);
        let mut expected_claims = Vec::new();

        for config in &configs {
            let masks = random_vector(&mut rng, 3 * config.num_rounds);
            let mut sum = vector.dot(&covector);
            let (folded, opening) = config.prove_with_carried_sum(
                &mut ps,
                &Identity::new(),
                vector,
                &mut covector,
                &mut sum,
                &masks,
                carried_sum,
            );
            vector = folded;
            covector.scalar_mul(opening.mask_rlc);
            let new_masks: Field64 = masks
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&opening.round_challenges)
                .map(|(mask, &challenge)| univariate_evaluate(mask, challenge))
                .sum();
            carried_sum = opening.mask_rlc * carried_sum
                / Field64::from(2).pow([config.num_rounds as u64])
                + new_masks;
            assert_eq!(sum, vector.dot(&covector) + carried_sum);
            expected_claims.push(sum);
        }

        let proof = ps.proof();
        let mut vs = VerifierState::new_std(&ds, &proof);
        let mut sum = initial_claim;
        for (config, expected) in configs.iter().zip(expected_claims) {
            let _ = config.verify(&mut vs, &mut sum).unwrap();
            assert_eq!(sum, expected);
        }
        vs.check_eof().unwrap();
    }

    #[test]
    fn test_single_round() {
        test_config(
            0,
            &Config::<Field64>::new(
                2,
                proof_of_work::Config::none(),
                1,
                SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(3),
                },
            ),
        );
    }

    #[test]
    fn test_two_rounds() {
        test_config(
            0,
            &Config::<Field64>::new(
                3,
                proof_of_work::Config::none(),
                2,
                SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(3),
                },
            ),
        );
    }

    #[test]
    fn test_three_rounds() {
        test_config(
            0,
            &Config::<Field64>::new(
                5,
                proof_of_work::Config::none(),
                3,
                SumcheckMode::ZeroKnowledge {
                    mask_length: SumcheckMaskLen::new(3),
                },
            ),
        );
    }

    #[test]
    fn deserialize_rejects_short_mask_length() {
        for n in 0..SumcheckMaskLen::MIN {
            assert!(serde_json::from_str::<SumcheckMaskLen>(&n.to_string()).is_err());

            let mut cbor = Vec::new();
            ciborium::into_writer(&n, &mut cbor).unwrap();
            assert!(ciborium::from_reader::<SumcheckMaskLen, _>(cbor.as_slice()).is_err());
        }

        let config = Config::<Field64>::new(
            2,
            proof_of_work::Config::none(),
            1,
            SumcheckMode::ZeroKnowledge {
                mask_length: SumcheckMaskLen::new(SumcheckMaskLen::MIN),
            },
        );
        crate::test_utils::test_serde(&config);

        let mut value = serde_json::to_value(&config).unwrap();
        value["mode"]["ZeroKnowledge"]["mask_length"] = serde_json::json!(2);
        assert!(serde_json::from_value::<Config<Field64>>(value).is_err());
    }

    #[test]
    fn test_field64_1() {
        test::<fields::Field64>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_2() {
        test::<fields::Field64_2>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field64_3() {
        test::<fields::Field64_3>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field128() {
        test::<fields::Field128>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field192() {
        test::<fields::Field192>();
    }

    #[test]
    #[ignore = "Somewhat expensive and redundant"]
    fn test_field256() {
        test::<fields::Field256>();
    }
}
