#mlp part

import numpy as np

class MLP():

    def __init__(self, vocabSize,BlockSize, EmbSize,HiddenLayerSize ,seed):
        self.rng = np.random.default_rng(seed)

        self.C = self.rng.normal(size = (vocabSize,EmbSize))

        self.W1 = self.rng.normal( size = (BlockSize * EmbSize, HiddenLayerSize)) * 0.3
        self.b1 = np.zeros(HiddenLayerSize,)

        self.W2 = self.rng.normal( size = (HiddenLayerSize, vocabSize)) * 0.01
        self.b2 = np.zeros(vocabSize,)

    def Forward(self, x):
        self.X = x
        self.Emb = self.C[self.X]
        self.Emb = self.Emb.reshape(self.X.shape[0],-1)

        self.H = np.tanh(self.Emb @ self.W1 + self.b1)
        Logits = self.H @ self.W2 + self.b2
        Logits = Logits - Logits.max(axis=1, keepdims=True)
        
        Score = np.exp(Logits)       
        self.Probs = Score / Score.sum(axis=1, keepdims=True)

        return self.Probs

    def Loss(self,Y):
        p =  self.Probs[np.arange(len(Y)),Y]
        loss = -np.log(p).mean()
        
        return loss

    def Back(self, Y):
        dLogits = self.Probs.copy()
        dLogits[np.arange(len(Y)),Y] -= 1
        dLogits = dLogits / len(Y)

        self.dw2 = self.H.T @ dLogits
        self.db2 = dLogits.sum(axis = 0)
        dH = dLogits @ self.W2.T
        dPre = dH * (1 - self.H**2)

        self.dw1  = self.Emb.T @ dPre
        self.db1 = dPre.sum(axis = 0)

        demb = dPre @ self.W1.T
        demb = demb.reshape(self.X.shape[0], self.X.shape[1], -1)
        self.dC = np.zeros_like(self.C)
        np.add.at(self.dC, self.X, demb)



    def Update(self,lr):
        self.W1 -= self.dw1 * lr
        self.b1 -= self.db1 * lr
        self.W2 -= self.dw2 * lr
        self.b2 -= self.db2 * lr
        self.C -= self.dC * lr

    