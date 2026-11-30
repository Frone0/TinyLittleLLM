import numpy as np
import Dataset 
import TestForNeural as test

rng = np.random.default_rng(48)

CountOfSymbols = 1
DictOfSymbols = {"abc" : {"d" : 1}}



TrainData, TestData = Dataset.ReadData()
StoI, ItoS = Dataset.MakeDictOfChars(TrainData + TestData)

VocabSize = len(set(TrainData + TestData))

xs_Test,ys_Test = test.MakeListsOfTestData(TestData,StoI)
xs_Train,ys_Train  =  test.MakeListsOfTestData(TrainData,StoI)

N = np.zeros((VocabSize,VocabSize), dtype = int)
global W
W = rng.normal(size = (VocabSize , VocabSize))


for i in range(len(TrainData) - CountOfSymbols):
    letter = TrainData[i]
    NextLetter = TrainData[i + CountOfSymbols]

    N[StoI[letter],StoI[NextLetter]] +=1 #Adds 1 to count of next letter after first key

global P # predictions 
P = N + 1 # gives atleast litttle chanche for evrything
P = P / P.sum(axis=1, keepdims=True) # divide each number in row on sum of row (to get chances)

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
    letterNum = rng.choice(VocabSize,p = row)
    
    return ItoS[letterNum]

print(ItoS[xs_Train[0]], ItoS[ys_Train[0]], TrainData[:2])

def CountLoss():
    L = P[xs_Test, ys_Test]
    loss = -np.log(L).mean()
    print(loss)

def GetBatchForTrain():
    global W
    idx = rng.integers(0,len(xs_Train),1000)

    x = xs_Train[idx]
    y = ys_Train[idx]

    X = np.eye(VocabSize)[x] # makes array where in each row only the current letter is 1 
  
    Logits = X @ W # the same thing as in perceptron like muiltiply everything but its weitght and sum them

    Score = np.exp(Logits)
    Prob = Score / Score.sum(axis=1, keepdims=True)

    p = Prob[np.arange(1000), y]
    loss = -np.log(p).mean()

    print(loss)

    BackPass(Prob,y,X)


def BackPass(Prob,y,X):
    global W
    DLogits = Prob.copy()
    DLogits[np.arange(1000),y] -= 1 #substarcts only on true letter to get it less than 0
    DLogits = DLogits / 1000 # divide 

    dW =  X.T @ DLogits
    W -= 50 * dW
    return


def train():
    global P
    global W

    for i in range(3000): 
        GetBatchForTrain()

    Score = np.exp(W)
    P = Score / Score.sum(axis=1, keepdims=True)


train()
CountLoss()
ask()



    