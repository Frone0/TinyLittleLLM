import numpy as np
import Paths
import torch

def ReadData():
    global Data
    Data = open(Paths.DataPath("DataSet.txt"), encoding="utf-8").read().replace("\x07", "")
    LenghtOfTraining = int(len(Data) * 0.9)


    return  Data[:LenghtOfTraining],Data[LenghtOfTraining:]


def MakeDictOfChars(Data):
    chars =  sorted(set(Data)) #All unic symbols

    DictStoI = {}
    DictItoS = {}

    for i, letter in enumerate(chars):
        DictStoI[letter] = i
        DictItoS[i] = letter

    return DictStoI,DictItoS, len(chars)

def MakeContext(Text,StoI,N):
    x = []
    y = []

    for i in range(len(Text) - N):
        ContextInNum = []
        Context = Text[i: i + N]
        Answer = Text[i + N]
 
        for j in range(N):
            ContextInNum.append(StoI[Context[j]])

        x.append(ContextInNum)
        y.append(StoI[Answer])

         
    
    return np.array(x), np.array(y)


def MakeBlocks(Text,StoI,N):
    x = []
    y = []

    for i in range(len(Text) - N):
        ContextInNum = []
        AnswerInNum = []
        Context = Text[i: i + N]
        Answer = Text[i + 1: i + N + 1]
    
        for j in range(N):
            ContextInNum.append(StoI[Context[j]])
            AnswerInNum.append(StoI[Answer[j]])


        x.append(ContextInNum)
        y.append(AnswerInNum)
    
    return np.array(x), np.array(y)


def TextToIds(Text, stoi):
   idslist = []

   for letter in Text:
       num = stoi[letter]
       idslist.append(num)

   IdTensor = torch.tensor(idslist)
   return IdTensor


def GetBatch(ids,blockSize,batchSize):
    starts = torch.randint(0,len(ids) - blockSize, (batchSize,))

    x = []
    y = []
    for s in starts:
        x.append(ids[s : s + blockSize])
        y.append(ids[s + 1 : s + 1 + blockSize])

    return torch.stack(x), torch.stack(y)


    

    



    
    
