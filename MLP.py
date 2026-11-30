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



    