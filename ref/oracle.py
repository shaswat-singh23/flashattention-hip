import numpy as np


def attention_streaming(Q, K, V, Bc=16):
    """Blocked attention with online softmax. This is the algorithm the kernel implements.

    Q, K, V: [N, d]. Returns [N, d].
    Rules:
      - Visit K/V in blocks of Bc rows. Never allocate an N x N array.
      - N does not have to be a multiple of Bc.
      - Must stay finite when scores are large.
    """
    N = K.shape[0]
    d = K.shape[1]
    m = np.full((N,1), -np.inf, dtype = np.float32)
    l = np.full((N,1), 0, dtype = np.float32)
    o = np.full((N,d), 0, dtype = np.float32)
    for j0 in range(0, N, Bc):
        block = (Q@K[j0:j0+Bc].T)/np.sqrt(d)
        mprime = np.maximum(m, block.max(axis=1, keepdims = True))
        alpha = np.exp(m-mprime)
        p = np.exp(block - mprime)
        l = alpha * l + p.sum(axis = 1, keepdims = True)
        o = alpha * o + p@V[j0:j0+Bc]
        m = mprime
    return np.divide(o,l)


    #raise NotImplementedError
