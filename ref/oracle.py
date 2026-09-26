import numpy as np


def attention_streaming(Q, K, V, Bc=16):
    """Blocked attention with online softmax. This is the algorithm the kernel implements.

    Q, K, V: [N, d]. Returns [N, d].
    Rules:
      - Visit K/V in blocks of Bc rows. Never allocate an N x N array.
      - N does not have to be a multiple of Bc.
      - Must stay finite when scores are large.
    """
    raise NotImplementedError
