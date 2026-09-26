import numpy as np


def attention_ref(Q, K, V):
    """Naive single-head attention in float64. Ground truth for everything else.

    Q, K, V: [N, d]. Returns [N, d].
    """
    Q, K, V = (x.astype(np.float64) for x in (Q, K, V))
    S = Q @ K.T / np.sqrt(Q.shape[1])
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P @ V
