//! A proof carries the hashes of rows that it does not open. Nothing else in it may say
//! what such a closed row holds, not even to someone who knows the whole witness.

use ark_ff::{AdditiveGroup, Field};
use ark_std::rand::{rngs::StdRng, SeedableRng};

use crate::{
    algebra::{
        embedding::Identity,
        fields::Field256,
        linear_form::{Evaluate, MultilinearExtension},
        random_vector, univariate_evaluate,
    },
    buffer::{Buffer, BufferMath, BufferOps},
    decoding::DecodingRegime,
    hash::{self, Hash},
    protocols::matrix_commit::{hash_rows, Encodable},
    transcript::{codecs::Empty, DomainSeparator, ProverState},
    whir::{
        commit::CommittedState,
        params::{Mode, Params, ProtocolConfig, RateSchedule},
    },
};

type F = Field256;

/// At 41 bits the masks fill their code to the last coefficient.
fn config() -> ProtocolConfig<Identity<F>> {
    ProtocolConfig::derive(Params {
        mode: Mode::ZeroKnowledge,
        regime: DecodingRegime::Johnson,
        bits: 41,
        pow: 0,
        hash: hash::SHA2,
        size: 1 << 12,
        rate: 2,
        folds: [2, 2],
        schedule: RateSchedule::Stepping,
    })
    .unwrap()
}

/// The value at `at` of the polynomial of least degree through `points`.
fn interpolate(points: &[(F, F)], at: F) -> F {
    let term = |i: usize| {
        let (x, y) = points[i];
        let others = points.iter().enumerate().filter(|(j, _)| *j != i);
        let (numerator, denominator) = others.fold((y, F::ONE), |(n, d), (_, &(other, _))| {
            (n * (at - other), d * (x - other))
        });
        numerator * denominator.inverse().expect("the points are distinct")
    };
    (0..points.len()).map(term).sum()
}

fn contains(bytes: &[u8], part: &[u8]) -> bool {
    bytes.windows(part.len()).any(|window| window == part)
}

/// Takes the right witness as a guess and tries to confirm it from a proof: the opened rows
/// give the mask, the mask gives the closed rows, and their hashes are in the proof.
#[test]
fn proof_does_not_confirm_a_guessed_witness() {
    let seed = 0x24;
    let config = config();
    let code = config.first_round().unwrap().code_switch.source();
    let depth = code.interleaving_depth();
    let mut rng = StdRng::seed_from_u64(seed);
    let witness = Buffer::<F>::random(&mut rng, config.params().size);
    let form = MultilinearExtension {
        point: random_vector(&mut rng, config.params().size.ilog2() as usize),
    };
    let value = form.evaluate(&Identity::new(), witness.to_slice());
    let ds = DomainSeparator::protocol(&"whir-test")
        .session(&"guessed witness")
        .instance(&Empty);

    // A row drawn twice leaves the guesser one equation short, so take a proof without one.
    let tries_max = 64;
    let (codeword, hints, opened) = (0..tries_max)
        .find_map(|_| {
            let mut prover_state = ProverState::new_std(&ds);
            let committed = config.commit(&mut prover_state, witness.clone());
            let CommittedState::Round { irs_witness, .. } = &committed.state else {
                panic!("the witness is large enough for a round");
            };
            let codeword = irs_witness.matrix.to_slice().to_vec();
            let _ = config.prove(&mut prover_state, committed, &[&form], &[value]);
            let hints = prover_state.proof().hints;
            let opened: Vec<usize> = (0..code.codeword_length())
                .filter(|row| {
                    let row = &codeword[row * depth..(row + 1) * depth];
                    contains(&hints, F::encoder().encode(row))
                })
                .collect();
            (opened.len() == code.in_domain_samples()).then_some((codeword, hints, opened))
        })
        .expect("a proof that opens no row twice");

    // What the witness alone would put into a row.
    let unmasked = |row: usize| -> Vec<F> {
        let point = code.evaluation_points(&[row])[0];
        let blocks = witness.to_slice().chunks_exact(code.message_length());
        blocks.map(|p| univariate_evaluate(p, point)).collect()
    };
    let points = code.evaluation_points(&opened);
    let differences: Vec<Vec<F>> = opened
        .iter()
        .map(|&row| {
            let shown = &codeword[row * depth..(row + 1) * depth];
            shown
                .iter()
                .zip(unmasked(row))
                .map(|(a, b)| *a - b)
                .collect()
        })
        .collect();
    let leaf_is_in_proof = |row: &[F]| {
        let engine = hash::ENGINES.retrieve(hash::SHA2).unwrap();
        let mut leaf = [Hash::default()];
        hash_rows(&*engine, row, &mut leaf);
        contains(&hints, &leaf[0].0)
    };

    let siblings = opened.iter().map(|row| row ^ 1);
    let closed: Vec<usize> = siblings.filter(|row| !opened.contains(row)).collect();
    assert!(closed.len() > opened.len() / 2);
    for row in closed {
        let real = &codeword[row * depth..(row + 1) * depth];
        assert!(
            leaf_is_in_proof(real),
            "the proof has the hash of row {row}"
        );

        let at = code.evaluation_points(&[row])[0];
        let guessed: Vec<F> = unmasked(row)
            .into_iter()
            .enumerate()
            .map(|(column, bare)| {
                let mask = points
                    .iter()
                    .zip(&differences)
                    .map(|(&x, d)| (x, d[column]));
                bare + interpolate(&mask.collect::<Vec<_>>(), at)
            })
            .collect();
        assert!(
            !leaf_is_in_proof(&guessed),
            "seed {seed}: closed row {row} confirms the guess"
        );
    }
}

/// The same for every code, the later ones and the code of the masks included: the opened
/// rows and the evaluation outside of the domain must not give a closed row to someone who
/// knows all that the mask of the code is added to.
#[test]
fn closed_rows_of_every_code_stay_hidden() {
    let mut rng = StdRng::seed_from_u64(0x391);
    let config = config();
    let first = config.first_round().unwrap();
    let mut codes = vec![first.code_switch.source(), first.code_switch.target()];
    codes.extend(config.tail_rounds().map(|round| round.code_switch.target()));
    assert_eq!(codes.len(), config.num_rounds() + 1);
    let layout = config.joint_masks().unwrap();
    let masked = codes
        .into_iter()
        .enumerate()
        .map(|(index, code)| {
            let mask = config.witness_mask(index).unwrap();
            (code, 0..mask.coefficients_per_polynomial, index != 0)
        })
        .chain([(&layout.commit, layout.blinder.clone(), true)]);

    for (index, (code, range, evaluated_outside)) in masked.enumerate() {
        let mut mask = vec![F::ZERO; range.end];
        mask[range.clone()].copy_from_slice(&random_vector(&mut rng, range.len()));
        // The guesser knows where the mask starts and divides that power out.
        let show = |x: F| {
            let shift = x.pow([range.start as u64]).inverse().unwrap();
            (x, univariate_evaluate(&mask, x) * shift)
        };
        let rows: Vec<usize> = (0..=code.in_domain_samples()).collect();
        let mut points = code.evaluation_points(&rows);
        let closed = points.pop().unwrap();
        if evaluated_outside {
            points.extend(random_vector::<F>(&mut rng, 1));
        }
        let shown: Vec<(F, F)> = points.into_iter().map(show).collect();
        assert_ne!(
            interpolate(&shown, closed),
            show(closed).1,
            "code {index} gives a closed row"
        );
    }
}
