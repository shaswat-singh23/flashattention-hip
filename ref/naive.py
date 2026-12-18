import numpy as np

def softmax(S):
    S-=S.max(axis=1,keepdims=True) #subtracts the max element of each row for avoiding overflow
    P = np.exp(S)
    return P/P.sum(axis=1,keepdims=True)

def attention (Q,K,V):
    S=Q@K.T/np.sqrt(Q.shape[1]) #does QKt/sqrt(d)
    P = softmax(S)
    return P@V