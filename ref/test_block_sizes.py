import numpy as np

from oracle import attention_streaming

def main():
    N = 4096
    d = 64
    rng = np.random.default_rng(0)

    Q = (rng.standard_normal((N, d))).astype(np.float32)
    K = rng.standard_normal((N, d)).astype(np.float32)
    V = rng.standard_normal((N, d)).astype(np.float32)

    out1 = attention_streaming(Q, K, V, 1)
    out7 = attention_streaming(Q, K, V, 7)
    out4096 = attention_streaming(Q, K, V, 4096)

    print((np.max(np.abs(out1 - out4096))))
    print((np.max(np.abs(out7 - out4096))))

    


if __name__ == "__main__":
    main()