import MLP 
import Dataset as data
import numpy as np
N = 3


TrainData, TestData = data.ReadData()
stoi, itos , VocabSize = data.MakeDictOfChars(TrainData)

X,Y = data.MakeContext(TrainData,stoi,N)


model = MLP.MLP(VocabSize,N,10,200,42)

probs = model.Forward(X[:32])

loss = model.Loss(Y[:32])

print(loss)
