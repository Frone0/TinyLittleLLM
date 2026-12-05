                                               
import torch                                               
import torch.nn.functional as F                                               
                                               
class MLP():                                               
                                               
    def __init__(self, vocabSize,BlockSize, EmbSize,HiddenLayerSize ,seed):                                               
        torch.manual_seed(seed)                                               
        self.C = torch.randn(vocabSize,EmbSize)                                               
        self.W1 = torch.randn(BlockSize * EmbSize, HiddenLayerSize) * 0.3                                                                                          
        self.b1 = torch.zeros(HiddenLayerSize,)                                               
        self.W2 = torch.randn(HiddenLayerSize, vocabSize) * 0.01                                                                                           
        self.b2 = torch.zeros(vocabSize,)     

        self.params = [self.C,self.W1,self.b1,self.W2,self.b2]
        for p in self.params:
            p.requires_grad = True                                          
                                               
    def Forward(self, x):                                               
        self.X = x                                               
        self.Emb = self.C[self.X]                                               
        self.Emb = self.Emb.reshape(self.X.shape[0],-1)                                               
        self.H = torch.tanh(self.Emb @ self.W1 + self.b1)                                               
        Logits = self.H @ self.W2 + self.b2                                                                                                                              
        return Logits   

    def loss(self, logits, y):
        loss = F.cross_entropy(logits,y) 
        return loss
                                                
    def Update(self,lr):
        with torch.no_grad():
            for p in self.params:
                p -= lr * p.grad
                p.grad = None

        
       
    