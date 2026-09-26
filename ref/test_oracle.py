import numpy as np

from oracle import attention_streaming
from reference import attention_ref

# (N, d, Bc, q_scale)
CASES = [
    (64, 64, 16, 1.0),
    (512, 64, 64, 1.0),
    (100, 64, 16, 1.0),   # tail block: N not a multiple of Bc
    (7, 64, 16, 1.0),     # N smaller than one block
    (256, 64, 32, 30.0),  # large scores: exp() overflows without max subtraction
]
TOL = 1e-4


def main():
    rng = np.random.default_rng(0)
    all_ok = True
    for N, d, Bc, s in CASES:
        Q = (rng.standard_normal((N, d)) * s).astype(np.float32)
        K = rng.standard_normal((N, d)).astype(np.float32)
        V = rng.standard_normal((N, d)).astype(np.float32)
        out = attention_streaming(Q, K, V, Bc=Bc)
        err = float(np.max(np.abs(out - attention_ref(Q, K, V))))
        ok = bool(np.isfinite(out).all()) and err < TOL
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  N={N:4d} d={d} Bc={Bc:3d} scale={s:5.1f}  max|err|={err:.2e}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
