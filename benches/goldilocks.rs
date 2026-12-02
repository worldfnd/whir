#![allow(clippy::wildcard_imports)]

use ark_ff::{
    AdditiveGroup, Field, Fp2, Fp2Config, Fp3, Fp3Config, Fp64, MontBackend, MontConfig, MontFp,
    PrimeField,
};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use divan::{black_box, counter::ItemsCount, Bencher};
use whir::algebra::fields::{
    goldilocks::{Acc, Acc2, Goldilocks, MODULUS},
    Field64 as CustomF, Field64_2 as CustomF2, Field64_3 as CustomF3,
};

#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
#[small_subgroup_base = "15"]
#[small_subgroup_power = "1"]
struct ArkGoldilocksConfig;
type ArkF = Fp64<MontBackend<ArkGoldilocksConfig, 1>>;

struct ArkF2Config;
impl Fp2Config for ArkF2Config {
    type Fp = ArkF;

    const NONRESIDUE: Self::Fp = MontFp!("7");

    const FROBENIUS_COEFF_FP2_C1: &'static [Self::Fp] =
        &[MontFp!("1"), MontFp!("18446744069414584320")];
}
type ArkF2 = Fp2<ArkF2Config>;

struct ArkF2OnCustomConfig;
impl Fp2Config for ArkF2OnCustomConfig {
    type Fp = CustomF;

    const NONRESIDUE: Self::Fp = CustomF::new(7);

    const FROBENIUS_COEFF_FP2_C1: &'static [Self::Fp] =
        &[CustomF::new(1), CustomF::new(18_446_744_069_414_584_320)];
}
type ArkF2OnCustom = Fp2<ArkF2OnCustomConfig>;

struct ArkF3Config;
impl Fp3Config for ArkF3Config {
    type Fp = ArkF;

    const NONRESIDUE: Self::Fp = MontFp!("2");

    const FROBENIUS_COEFF_FP3_C1: &'static [Self::Fp] = &[
        MontFp!("1"),
        MontFp!("4294967295"),
        MontFp!("18446744065119617025"),
    ];

    const FROBENIUS_COEFF_FP3_C2: &'static [Self::Fp] = &[
        MontFp!("1"),
        MontFp!("18446744065119617025"),
        MontFp!("4294967295"),
    ];

    const TWO_ADICITY: u32 = 32;

    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
        Fp3::new(MontFp!("5944137876247729999"), MontFp!("0"), MontFp!("0"));

    #[allow(clippy::unreadable_literal)]
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] =
        &[0x80000002fffffffe, 0x80000002fffffffc, 0x7ffffffe];
}
type ArkF3 = Fp3<ArkF3Config>;

const N: usize = 1024;

fn random_raw(seed: u64, len: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen::<u64>() % MODULUS).collect()
}

fn to_field<F: PrimeField>(raw: &[u64]) -> Vec<F> {
    raw.iter().map(|&x| F::from(x)).collect()
}

fn to_custom_f2(raw: &[u64]) -> Vec<CustomF2> {
    raw.chunks_exact(2)
        .map(|c| CustomF2::new(CustomF::from(c[0]), CustomF::from(c[1])))
        .collect()
}

fn to_fp2<F: PrimeField, C: Fp2Config<Fp = F>>(raw: &[u64]) -> Vec<Fp2<C>> {
    raw.chunks_exact(2)
        .map(|c| Fp2::new(F::from(c[0]), F::from(c[1])))
        .collect()
}

fn to_fp3<F: PrimeField, C: Fp3Config<Fp = F>>(raw: &[u64]) -> Vec<Fp3<C>> {
    raw.as_chunks::<3>()
        .0
        .iter()
        .map(|c| Fp3::new(F::from(c[0]), F::from(c[1]), F::from(c[2])))
        .collect()
}

mod add {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(1, N));
        let b = to_field::<CustomF>(&random_raw(2, N));
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] + b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(1, N));
        let b = to_field::<ArkF>(&random_raw(2, N));
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] + b[i];
            }
            black_box(&out);
        });
    }
}

mod sub {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(1, N));
        let b = to_field::<CustomF>(&random_raw(2, N));
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] - b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(1, N));
        let b = to_field::<ArkF>(&random_raw(2, N));
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] - b[i];
            }
            black_box(&out);
        });
    }
}

mod mul {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(1, N));
        let b = to_field::<CustomF>(&random_raw(2, N));
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(1, N));
        let b = to_field::<ArkF>(&random_raw(2, N));
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }
}

mod mul_chain {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(3, N));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = CustomF::ONE;
            for &x in &a {
                acc *= x;
            }
            black_box(acc)
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(3, N));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = ArkF::ONE;
            for &x in &a {
                acc *= x;
            }
            black_box(acc)
        });
    }
}

mod square {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(4, N));
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].square();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(4, N));
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].square();
            }
            black_box(&out);
        });
    }
}

mod inverse {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let raw: Vec<u64> = random_raw(5, N)
            .into_iter()
            .map(|x| if x == 0 { 1 } else { x })
            .collect();
        let a = to_field::<CustomF>(&raw);
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].inverse().unwrap();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let raw: Vec<u64> = random_raw(5, N)
            .into_iter()
            .map(|x| if x == 0 { 1 } else { x })
            .collect();
        let a = to_field::<ArkF>(&raw);
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].inverse().unwrap();
            }
            black_box(&out);
        });
    }
}

mod mul_add_add {
    use super::*;

    #[divan::bench]
    fn custom_fused(bencher: Bencher) {
        let a: Vec<_> = random_raw(1, N).into_iter().map(Goldilocks::new).collect();
        let b: Vec<_> = random_raw(2, N).into_iter().map(Goldilocks::new).collect();
        let c: Vec<_> = random_raw(3, N).into_iter().map(Goldilocks::new).collect();
        let d: Vec<_> = random_raw(4, N).into_iter().map(Goldilocks::new).collect();
        let mut out = vec![Goldilocks::new(0u64); N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = (a[i] * b[i] + c[i] + d[i]).reduce_u64();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn custom_naive(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(1, N));
        let b = to_field::<CustomF>(&random_raw(2, N));
        let c = to_field::<CustomF>(&random_raw(3, N));
        let d = to_field::<CustomF>(&random_raw(4, N));
        let mut out = vec![CustomF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i] + c[i] + d[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(1, N));
        let b = to_field::<ArkF>(&random_raw(2, N));
        let c = to_field::<ArkF>(&random_raw(3, N));
        let d = to_field::<ArkF>(&random_raw(4, N));
        let mut out = vec![ArkF::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i] + c[i] + d[i];
            }
            black_box(&out);
        });
    }
}

mod sum_of_products_8 {
    use super::*;

    const GROUPS: usize = N / 8;

    // The loops write through `iter_mut` rather than `out[g]`. With a bounds check after
    // the computation, LLVM's InstCombine sinks the branch-free reduction past it and
    // Reassociate then reorders the multiply-accumulate, making the loop ~10% slower.
    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_field::<CustomF>(&random_raw(10, N));
        let b = to_field::<CustomF>(&random_raw(11, N));
        let mut out = vec![CustomF::ZERO; GROUPS];
        bencher.counter(ItemsCount::new(GROUPS)).bench_local(|| {
            for (o, (ca, cb)) in out
                .iter_mut()
                .zip(a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0))
            {
                *o = CustomF::sum_of_products(ca, cb);
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(10, N));
        let b = to_field::<ArkF>(&random_raw(11, N));
        let mut out = vec![ArkF::ZERO; GROUPS];
        bencher.counter(ItemsCount::new(GROUPS)).bench_local(|| {
            for (o, (ca, cb)) in out
                .iter_mut()
                .zip(a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0))
            {
                *o = ArkF::sum_of_products(ca, cb);
            }
            black_box(&out);
        });
    }
}

mod dot_product {
    use super::*;

    #[divan::bench]
    fn custom_acc(bencher: Bencher) {
        let a: Vec<_> = random_raw(20, N).into_iter().map(Goldilocks::new).collect();
        let b: Vec<_> = random_raw(21, N).into_iter().map(Goldilocks::new).collect();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = Goldilocks::<Acc>::ZERO;
            for (&x, &y) in a.iter().zip(&b) {
                acc += x * y;
            }
            black_box(acc.reduce_u64())
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_field::<ArkF>(&random_raw(20, N));
        let b = to_field::<ArkF>(&random_raw(21, N));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = ArkF::ZERO;
            for i in 0..N {
                acc += a[i] * b[i];
            }
            black_box(acc)
        });
    }
}

mod fp2_add {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(40, N * 2));
        let b = to_custom_f2(&random_raw(41, N * 2));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] + b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(40, N * 2));
        let b = to_fp2::<ArkF, ArkF2Config>(&random_raw(41, N * 2));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] + b[i];
            }
            black_box(&out);
        });
    }
}

mod fp2_sub {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(40, N * 2));
        let b = to_custom_f2(&random_raw(41, N * 2));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] - b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(40, N * 2));
        let b = to_fp2::<ArkF, ArkF2Config>(&random_raw(41, N * 2));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] - b[i];
            }
            black_box(&out);
        });
    }
}

mod fp2_mul {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(40, N * 2));
        let b = to_custom_f2(&random_raw(41, N * 2));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn ark_fp2_on_custom(bencher: Bencher) {
        let a = to_fp2::<CustomF, ArkF2OnCustomConfig>(&random_raw(40, N * 2));
        let b = to_fp2::<CustomF, ArkF2OnCustomConfig>(&random_raw(41, N * 2));
        let mut out = vec![ArkF2OnCustom::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(40, N * 2));
        let b = to_fp2::<ArkF, ArkF2Config>(&random_raw(41, N * 2));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }
}

mod fp2_square {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(42, N * 2));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].square();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn ark_fp2_on_custom(bencher: Bencher) {
        let a = to_fp2::<CustomF, ArkF2OnCustomConfig>(&random_raw(42, N * 2));
        let mut out = vec![ArkF2OnCustom::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].square();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(42, N * 2));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].square();
            }
            black_box(&out);
        });
    }
}

mod fp2_inverse {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(43, N * 2));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].inverse().unwrap();
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(43, N * 2));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].inverse().unwrap();
            }
            black_box(&out);
        });
    }
}

mod fp2_mul_base {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(44, N * 2));
        let s = to_field::<CustomF>(&random_raw(45, N));
        let mut out = vec![CustomF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].mul_by_base_prime_field(&s[i]);
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(44, N * 2));
        let s = to_field::<ArkF>(&random_raw(45, N));
        let mut out = vec![ArkF2::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i].mul_by_base_prime_field(&s[i]);
            }
            black_box(&out);
        });
    }
}

mod fp2_dot_product {
    use super::*;

    #[divan::bench]
    fn custom_acc2(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(46, N * 2));
        let b = to_custom_f2(&random_raw(47, N * 2));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = Acc2::ZERO;
            for (&x, &y) in a.iter().zip(&b) {
                acc.add_product(x, y);
            }
            black_box(acc.reduce())
        });
    }

    #[divan::bench]
    fn custom_naive(bencher: Bencher) {
        let a = to_custom_f2(&random_raw(46, N * 2));
        let b = to_custom_f2(&random_raw(47, N * 2));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = CustomF2::ZERO;
            for (&x, &y) in a.iter().zip(&b) {
                acc += x * y;
            }
            black_box(acc)
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp2::<ArkF, ArkF2Config>(&random_raw(46, N * 2));
        let b = to_fp2::<ArkF, ArkF2Config>(&random_raw(47, N * 2));
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut acc = ArkF2::ZERO;
            for (&x, &y) in a.iter().zip(&b) {
                acc += x * y;
            }
            black_box(acc)
        });
    }
}

mod fp3_mul {
    use super::*;

    #[divan::bench]
    fn custom(bencher: Bencher) {
        let a = to_fp3::<CustomF, _>(&random_raw(30, N * 3));
        let b = to_fp3::<CustomF, _>(&random_raw(31, N * 3));
        let mut out = vec![CustomF3::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }

    #[divan::bench]
    fn arkworks(bencher: Bencher) {
        let a = to_fp3::<ArkF, ArkF3Config>(&random_raw(30, N * 3));
        let b = to_fp3::<ArkF, ArkF3Config>(&random_raw(31, N * 3));
        let mut out = vec![ArkF3::ZERO; N];
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(&out);
        });
    }
}

fn main() {
    divan::main();
}
