//! Non-succinct linear opening (Construction 7.2, p.43). HVZK in ZK mode.

use ark_ff::Field;
use ark_std::rand::{distributions::Standard, prelude::Distribution};
use serde::{Deserialize, Serialize};

use crate::{
    algebra::{embedding::Identity, multilinear_extend, univariate_evaluate},
    buffer::{Buffer, BufferMath, BufferOps},
    protocols::{irs_commit, proof_of_work, sumcheck},
    transcript::{
        Codec, DuplexSpongeInit, DuplexSpongeInterface, ProverState, VerificationResult,
        VerifierMessage, VerifierState,
    },
    utils::zip_strict,
    verify,
};

#[must_use]
pub struct Opening<F: Field> {
    pub evaluation_points: Vec<F>,
    pub linear_form_evaluation: F,
}

/// Standard / ZeroKnowledge selector for basecase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BasecaseMode {
    Standard,
    ZeroKnowledge,
}

#[must_use]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(bound = "")]
pub struct Config<'a, F: Field> {
    commit: &'a irs_commit::Config<Identity<F>>,
    sumcheck: sumcheck::Config<F>,
    mode: BasecaseMode,
    pow: proof_of_work::Config,
}

impl<'a, F: Field> Config<'a, F> {
    /// Standard: the PoW covers the final-query gap, since queries are sized
    /// for `bits - pow`. ZK: it covers the γ-combination gap (Lemma 7.4) and
    /// may be `none()` when the analytic floor already clears the target.
    pub const fn new(
        commit: &'a irs_commit::Config<Identity<F>>,
        sumcheck: sumcheck::Config<F>,
        mode: BasecaseMode,
        pow: proof_of_work::Config,
    ) -> Self {
        Self {
            commit,
            sumcheck,
            mode,
            pow,
        }
    }

    pub const fn commit(&self) -> &'a irs_commit::Config<Identity<F>> {
        self.commit
    }

    pub const fn sumcheck(&self) -> &sumcheck::Config<F> {
        &self.sumcheck
    }

    pub const fn mode(&self) -> BasecaseMode {
        self.mode
    }

    pub const fn pow(&self) -> proof_of_work::Config {
        self.pow
    }

    pub const fn size(&self) -> usize {
        self.sumcheck.initial_size()
    }

    pub const fn is_zk(&self) -> bool {
        matches!(self.mode, BasecaseMode::ZeroKnowledge)
    }

    pub fn prove<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        mut vector: Buffer<F>,
        witness: &irs_commit::Witness<F>,
        mut covector: Buffer<F>,
        mut sum: F,
    ) -> Opening<F>
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        F: Codec,
        Standard: Distribution<F>,
    {
        assert_eq!(self.commit.interleaving_depth(), 1);
        assert_eq!(self.commit.num_vectors(), 1);
        assert_eq!(self.commit.vector_size(), self.sumcheck.initial_size());
        assert_eq!(self.sumcheck.final_size(), 1.min(self.commit.vector_size()));
        debug_assert_eq!(vector.dot(&covector), sum);
        if self.size() == 0 {
            return Opening {
                evaluation_points: Vec::new(),
                linear_form_evaluation: F::ZERO,
            };
        }

        let blinding_witness =
            self.maybe_blind_prove(prover_state, &mut vector, witness, &covector, &mut sum);
        // Grind the final-query gap after the vector is fixed, before the indices are drawn.
        if !self.is_zk() {
            self.pow.prove(prover_state);
        }

        let witnesses: Vec<&irs_commit::Witness<F>> = blinding_witness
            .as_ref()
            .map_or_else(|| vec![witness], |b| vec![b, witness]);
        let _ = self.commit.open(prover_state, &witnesses);

        let (vector, opening) = self.sumcheck.prove(
            prover_state,
            &Identity::new(),
            vector,
            &mut covector,
            &mut sum,
            &[],
        );
        let point = opening.round_challenges;

        // Negligible event over a challenge-sized field; without it the verifier
        // cannot derive `l(r) = sum / vector_mle(r)`.
        assert!(
            !vector.to_slice().first().expect("Proof failed").is_zero(),
            "Proof failed"
        );

        Opening {
            evaluation_points: point,
            linear_form_evaluation: *covector.to_slice().first().expect("Proof failed"),
        }
    }

    /// ZK: commits a blinding codeword, runs the RLC, mutates `vector`/`sum` to
    /// the combined values, sends them cleartext. Standard: sends `vector` and
    /// `witness.masks` cleartext (no ZK).
    fn maybe_blind_prove<H, R>(
        &self,
        prover_state: &mut ProverState<H, R>,
        vector: &mut Buffer<F>,
        witness: &irs_commit::Witness<F>,
        covector: &Buffer<F>,
        sum: &mut F,
    ) -> Option<irs_commit::Witness<F>>
    where
        H: DuplexSpongeInterface<U = u8>,
        R: DuplexSpongeInit<U = u8>,
        F: Codec,
        Standard: Distribution<F>,
    {
        match self.mode {
            BasecaseMode::Standard => {
                prover_state.prover_messages(vector.to_slice());
                prover_state.prover_messages(witness.masks.to_slice());
                None
            }
            BasecaseMode::ZeroKnowledge => {
                let mut blinding_vector = Buffer::random(&mut prover_state.rng(), vector.len());
                let blinding_witness = self.commit.commit(prover_state, &[&blinding_vector]);
                let blinding_inner_product = blinding_vector.dot(covector);
                prover_state.prover_message(&blinding_inner_product);

                // Grind the Theorem 7.1 γ-combination gap before γ is sampled.
                self.pow.prove(prover_state);

                let combination_randomness = prover_state.verifier_message::<F>();
                assert!(!combination_randomness.is_zero(), "Proof failed");

                vector.mixed_scalar_mul_add_to(
                    &Identity::<F>::new(),
                    &mut blinding_vector,
                    combination_randomness,
                );
                *vector = blinding_vector;
                prover_state.prover_messages(vector.to_slice());

                let mut combined_irs_randomness = blinding_witness.masks.clone();
                witness.masks.mixed_scalar_mul_add_to(
                    &Identity::<F>::new(),
                    &mut combined_irs_randomness,
                    combination_randomness,
                );
                prover_state.prover_messages(combined_irs_randomness.to_slice());

                *sum = blinding_inner_product + combination_randomness * *sum;
                Some(blinding_witness)
            }
        }
    }

    pub fn verify<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        commitment: &irs_commit::Commitment,
        mut sum: F,
    ) -> VerificationResult<Opening<F>>
    where
        H: DuplexSpongeInterface<U = u8>,
        F: Codec,
    {
        assert_eq!(self.commit.interleaving_depth(), 1);
        assert_eq!(self.commit.num_vectors(), 1);
        assert_eq!(self.commit.vector_size(), self.sumcheck.initial_size());
        assert_eq!(self.sumcheck.final_size(), 1.min(self.commit.vector_size()));
        if self.size() == 0 {
            return Ok(Opening {
                evaluation_points: Vec::new(),
                linear_form_evaluation: F::ZERO,
            });
        }

        let blind = self.maybe_receive_blind(verifier_state, &mut sum)?;

        let vector = verifier_state.prover_messages_vec(self.commit.vector_size())?;
        let irs_randomness = verifier_state
            .prover_messages_vec(self.commit.mask_length() * self.commit.num_messages())?;
        if !self.is_zk() {
            self.pow.verify(verifier_state)?;
        }

        let (commitments, weights): (Vec<&irs_commit::Commitment>, Vec<F>) = match &blind {
            Some((b, gamma)) => (vec![b, commitment], vec![F::ONE, *gamma]),
            None => (vec![commitment], vec![F::ONE]),
        };
        let evals = self.commit.verify(verifier_state, &commitments)?;

        // Spot-check: Enc_C(vector, irs_randomness)(x) = Σ weights · opened_row(x).
        for (&point, value) in zip_strict(&evals.points, evals.values(&weights)) {
            let expected = univariate_evaluate(&vector, point)
                + point.pow([self.commit.message_length() as u64])
                    * univariate_evaluate(&irs_randomness, point);
            verify!(value == expected);
        }

        let point = self
            .sumcheck
            .verify(verifier_state, &mut sum)?
            .round_challenges;

        // l(r) = sum / vector_mle(r), where l is the implicit linear form.
        let mle = multilinear_extend(&vector, &point);
        verify!(!mle.is_zero());
        let linear_mle = sum / mle;

        Ok(Opening {
            evaluation_points: point,
            linear_form_evaluation: linear_mle,
        })
    }

    /// ZK: reads the blinding commitment + μ' + γ, mutates `sum` to the
    /// combined value, returns `(commitment, γ)`. Standard: no-op.
    fn maybe_receive_blind<H>(
        &self,
        verifier_state: &mut VerifierState<H>,
        sum: &mut F,
    ) -> VerificationResult<Option<(irs_commit::Commitment, F)>>
    where
        H: DuplexSpongeInterface<U = u8>,
        F: Codec,
    {
        match self.mode {
            BasecaseMode::Standard => Ok(None),
            BasecaseMode::ZeroKnowledge => {
                let blinding_commitment = self.commit.receive_commitment(verifier_state)?;
                let blinding_inner_product: F = verifier_state.prover_message()?;
                // Grind the Theorem 7.1 γ-combination gap before γ is sampled.
                self.pow.verify(verifier_state)?;
                let combination_randomness: F = verifier_state.verifier_message();
                verify!(!combination_randomness.is_zero());
                *sum = blinding_inner_product + combination_randomness * *sum;
                Ok(Some((blinding_commitment, combination_randomness)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use proptest::{bool, prelude::Strategy, prop_assert, proptest};
    #[cfg(feature = "tracing")]
    use tracing::instrument;

    use super::*;
    use crate::{
        algebra::fields,
        bits::Bits,
        hash::BLAKE3,
        protocols::proof_of_work,
        transcript::{codecs::U64, DomainSeparator},
    };

    #[cfg_attr(feature = "tracing", instrument)]
    fn test_config<F>(seed: u64, config: &Config<'_, F>)
    where
        F: Field + Codec,
        Standard: Distribution<F>,
    {
        let instance = U64(seed);
        let ds = DomainSeparator::protocol(config)
            .session(&format!("Test at {}:{}", file!(), line!()))
            .instance(&instance);
        let mut rng = StdRng::seed_from_u64(seed);
        let vector = Buffer::random(&mut rng, config.size());
        let covector = Buffer::random(&mut rng, config.size());
        let sum = vector.dot(&covector);

        let mut prover_state = ProverState::new_std(&ds);
        let witness = config.commit.commit(&mut prover_state, &[&vector]);
        let prover_result = config.prove(
            &mut prover_state,
            vector.clone(),
            &witness,
            covector.clone(),
            sum,
        );
        assert_eq!(
            multilinear_extend(covector.to_slice(), &prover_result.evaluation_points),
            prover_result.linear_form_evaluation
        );
        let proof = prover_state.proof();

        let mut verifier_state = VerifierState::new_std(&ds, &proof);
        let commitment = config
            .commit
            .receive_commitment(&mut verifier_state)
            .unwrap();
        let verifier_result = config
            .verify(&mut verifier_state, &commitment, sum)
            .unwrap();
        assert_eq!(
            verifier_result.evaluation_points,
            prover_result.evaluation_points
        );
        assert_eq!(
            verifier_result.linear_form_evaluation,
            prover_result.linear_form_evaluation
        );
        verifier_state.check_eof().unwrap();
    }

    fn test<F: Field + Codec>()
    where
        Standard: Distribution<F>,
    {
        crate::test_utils::init();
        let configs = (0_usize..1 << 10, 0_usize..1 << 10).prop_flat_map(|(size, mask_length)| {
            (
                irs_commit::Config::arbitrary(Identity::<F>::new(), 1, size, mask_length, 1),
                bool::weighted(0.8),
            )
        });
        proptest!(|(seed: u64, (commit, is_zk) in configs, pow in proof_of_work::Config::arbitrary())| {
            let config = Config::new(
                &commit,
                sumcheck::Config::new(
                    commit.vector_size(),
                    proof_of_work::Config::none(),
                    commit.vector_size().next_power_of_two().trailing_zeros() as usize,
                    sumcheck::SumcheckMode::Standard,
                ),
                if is_zk { BasecaseMode::ZeroKnowledge } else { BasecaseMode::Standard },
                pow,
            );
            test_config(seed, &config);
        });
    }

    /// A Standard-mode proof without the final-query PoW must be rejected.
    #[test]
    fn standard_verify_rejects_missing_pow() {
        type F = fields::Field64;
        crate::test_utils::init();
        let pow = proof_of_work::Config::grind_to(Bits::new(30.0), Bits::new(0.0), BLAKE3).unwrap();
        // Size 0 returns before the PoW: there is nothing to open.
        let commits = (1_usize..1 << 10, 0_usize..1 << 10).prop_flat_map(|(size, mask_length)| {
            irs_commit::Config::arbitrary(Identity::<F>::new(), 1, size, mask_length, 1)
        });
        proptest!(|(seed: u64, commit in commits)| {
            let sumcheck = sumcheck::Config::new(
                commit.vector_size(),
                proof_of_work::Config::none(),
                commit.vector_size().next_power_of_two().trailing_zeros() as usize,
                sumcheck::SumcheckMode::Standard,
            );
            let prover = Config::new(
                &commit,
                sumcheck.clone(),
                BasecaseMode::Standard,
                proof_of_work::Config::none(),
            );
            let verifier = Config::new(&commit, sumcheck, BasecaseMode::Standard, pow);

            let instance = U64(seed);
            let ds = DomainSeparator::protocol(&prover)
                .session(&format!("Test at {}:{}", file!(), line!()))
                .instance(&instance);
            let mut rng = StdRng::seed_from_u64(seed);
            let vector = Buffer::random(&mut rng, prover.size());
            let covector = Buffer::random(&mut rng, prover.size());
            let sum = vector.dot(&covector);
            let mut prover_state = ProverState::new_std(&ds);
            let witness = commit.commit(&mut prover_state, &[&vector]);
            let _ = prover.prove(&mut prover_state, vector, &witness, covector, sum);
            let proof = prover_state.proof();

            let mut verifier_state = VerifierState::new_std(&ds, &proof);
            let commitment = commit.receive_commitment(&mut verifier_state).unwrap();
            // `verifier_panics` turns the rejection into a panic.
            let result = catch_unwind(AssertUnwindSafe(|| {
                verifier.verify(&mut verifier_state, &commitment, sum)
            }));
            prop_assert!(!matches!(result, Ok(Ok(_))));
        });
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
