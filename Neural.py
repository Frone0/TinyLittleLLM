import numpy as np
import Dataset 
import TestForNeural as test


CountOfSymbols = 1
DictOfSymbols = {"abc" : {"d" : 1}}



TrainData, TestData = Dataset.ReadData()
StoI, ItoS = Dataset.MakeDictOfChars(TrainData + TestData)

VocabSize = len(set(TrainData + TestData))

xs,ys = test.MakeListsOfTestData(TestData)

N = np.zeros((VocabSize,VocabSize), dtype = int)

for i in range(len(TrainData) - CountOfSymbols):
    Firstkey = TrainData[i]
    SecondKey = TrainData[i + CountOfSymbols]

    N[StoI[Firstkey],StoI[SecondKey]] +=1

P = N + 1
P = P / P.sum(axis=1, keepdims=True)

#print(N[StoI["п"],StoI["т"]])


def ask():
    while True:
        FirstWord = input("Input first words: ")
        Generate(FirstWord)


def Generate(FirstWord):
    
    Token = FirstWord[-CountOfSymbols:]
    LettersAdded = 0
    Text = Token
    
    while True:            
        letter = GetNextLetter(Token)
        print(letter,end = "",flush = True)
        LettersAdded += 1
        Text += letter
        Token = Text[LettersAdded: LettersAdded + CountOfSymbols]
        if(letter == "."):
            return

def GetNextLetter(Token):
    row = P[StoI[Token]]
    letterNum = np.random.choice(VocabSize,p = row)
    
    return ItoS[letterNum]


def CountLoss():
    x = []
    for i in range(len(xs)):
        x.append(StoI[xs[i]])

    y = []
    for i in range(len(ys)):
        y.append(StoI[ys[i]])

    L = P[x, y]
    loss = -np.log(L).mean()
    print(loss)

CountLoss()