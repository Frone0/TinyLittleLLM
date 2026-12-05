import torch
import torch.nn.functional as F     

device = "cuda" if torch.cuda.is_available() else "cpu"

def LayerNorm(x,gain,shift):
    average = x.mean(dim = -1, keepdim = True)
    spread = x.std(dim = -1, keepdim = True)
    normal = (x - average) / (spread + 0.00001)

    return normal * gain + shift

class Attention:
    def __init__(self, VocabSize,EmbSize,BlockSize,seed,HeadsNum,BlocsNum):
        torch.manual_seed(seed)
        self.C = torch.randn(VocabSize, EmbSize, device=device)
        self.P = torch.randn(BlockSize,EmbSize, device=device)
        self.Wout = torch.randn(EmbSize,VocabSize, device=device) * 0.01
        self.Bout = torch.zeros(VocabSize, device=device)

        self.gf = torch.ones(EmbSize, device=device)
        self.sf = torch.zeros(EmbSize, device=device)

        self.blocks = []
        
            
        self.params = [self.C,self.P,self.Wout,self.Bout,self.gf,self.sf] 
        for i in range(BlocsNum):
            self.blocks.append(Block(EmbSize,BlockSize,HeadsNum))
            self.params += self.blocks[i].params

        for p in self.params:
            p.requires_grad = True 

        self.BlocsNum = BlocsNum

    def Forward(self, X):                                               
        self.X = X                                               
        x = self.C[X] + self.P 
        for block in self.blocks:
            x = block.Forward(x)

        nx = LayerNorm(x,self.gf,self.sf)
        logits = nx @ self.Wout + self.Bout                                                                                               
        return logits   

    def loss(self, logits, y):
            logits = logits.reshape(shape = (-1, logits.shape[-1]))
            y = y.reshape(shape = (-1,))
            loss = F.cross_entropy(logits,y) 
            return loss

    def Update(self,lr):
        with torch.no_grad():
            for p in self.params:
                p -= lr * p.grad
                p.grad = None



class Block:
    def __init__(self,EmbSize,BlockSize,HeadsNum):
        self.w1 = torch.randn(EmbSize, EmbSize * 4, device=device) / EmbSize ** 0.5
        self.b1 = torch.zeros(EmbSize * 4, device=device)
        self.w2 = torch.randn(EmbSize* 4, EmbSize, device=device) / (EmbSize * 4) ** 0.5
        self.b2 = torch.zeros(EmbSize, device=device)

        self.g1 = torch.ones(EmbSize, device=device)
        self.g2 = torch.ones(EmbSize, device=device)
        self.s1 = torch.zeros(EmbSize, device=device)
        self.s2 = torch.zeros(EmbSize, device=device)
    
        self.Wqs = []
        self.Wks = []
        self.Wvs = []
        for i in range(HeadsNum):
            self.Wqs.append(torch.randn(EmbSize,EmbSize // HeadsNum, device=device) / EmbSize ** 0.5)
            self.Wks.append(torch.randn(EmbSize,EmbSize // HeadsNum, device=device) / EmbSize ** 0.5)
            self.Wvs.append(torch.randn(EmbSize,EmbSize // HeadsNum, device=device) / EmbSize ** 0.5)
    
        self.HeadsNum = HeadsNum
    
        self.tril = torch.tril(torch.ones(BlockSize,BlockSize, device=device))
    
        self.params = [self.w1 ,self.b1,self.w2,self.b2,self.g1,self.g2,self.s1,self.s2] + self.Wqs + self.Wks + self.Wvs
        for p in self.params:
            p.requires_grad = True 

        

    def Forward(self, X):                                                                                        
        results = []
        xn = LayerNorm(X,self.g1,self.s1)
        for i in range( self.HeadsNum):
            r = self.Head(xn,self.Wqs[i],self.Wks[i],self.Wvs[i])
            results.append(r)

        together = torch.cat(results,dim = -1)

        X = X + together

        xn = LayerNorm(X,self.g2,self.s2)
        h = torch.tanh(xn @ self.w1 + self.b1) 
        X = X + h @ self.w2 + self.b2
        
                                                                                                   
        return X   

    def Head(self,x,Wq,Wk,Wv ):
            q = x @ Wq
            k = x @ Wk 
            v = x @ Wv
            
            scores = q @ k.transpose(1,2) / Wq.shape[1] ** 0.5  
            scores = scores.masked_fill(self.tril == 0, float('-inf'))    
            wei = torch.softmax(scores,dim = 2)  
    
            return wei @ v
