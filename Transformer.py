import Dataset as data
import torch

TrainData, TestData = data.ReadData()
stoi, itos , VocabSize = data.MakeDictOfChars(TrainData)

X_train,Y_train = data.MakeBlocks(TrainData,stoi,4)


print(X_train.shape, Y_train.shape)
print([itos[n] for n in X_train[0]])
print([itos[n] for n in Y_train[0]])