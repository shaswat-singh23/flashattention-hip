import numpy as np
from reference import attention_ref
from naive import attention

rng = np.random.default_rng(0)
for N, scale in [(7, 1), (100, 1), (512, 1), (256, 30)]:
    Q = (rng.standard_normal((N, 64)) * scale).astype(np.float32)
    K, V = (rng.standard_normal((N, 64)).astype(np.float32) for _ in range(2))
    out, ref = attention(Q, K, V), attention_ref(Q, K, V)
    out, ref = attention(Q.astype(np.float64), K.astype(np.float64), V.astype(np.float64)), attention_ref(Q,K,V)
    print(N, scale, np.allclose(out, ref, atol=1e-5), np.abs(out - ref).max())