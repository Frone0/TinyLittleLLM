import MLP 
import Dataset as data
import numpy as np

N = 4
seed = 42
rng = np.random.default_rng(seed)

TrainData, TestData = data.ReadData()
stoi, itos , VocabSize = data.MakeDictOfChars(TrainData)

X_train,Y_train = data.MakeContext(TrainData,stoi,N)
X_Test,Y_Test = data.MakeContext(TestData,stoi,N)

model = MLP.MLP(VocabSize,N,25,250,seed)


def Train():
    for i in range(30000):
        idx = rng.integers(0,len(X_train),100)

        model.Forward(X_train[idx])
        loss = model.Loss(Y_train[idx])
        model.Back(Y_train[idx])

        if(i > 10000):
            lr = 0.01
        elif(i > 20000):
            lr = 0.003
        else:
            lr = 0.1
            
        model.Update(lr)

        if(i % 1000 == 0):
             print(loss)

    check()



def check():
    model.Forward(X_Test)
    loss = model.Loss(Y_Test)
    print("Test: ")
    print(loss)


Train()



def ask():
    while True:
        FirstWord = input("Input first words: ")
        Generate(FirstWord)


def Generate(FirstWord):
    Token = FirstWord[-N:]
    LettersAdded = 0
    Text = Token
    
    while True:            
        letter = GetNextLetter(Token)
        print(letter,end = "",flush = True)
        LettersAdded += 1
        Text += letter
        Token = Text[LettersAdded: LettersAdded + N]
        if(letter == "."):
            return

def GetNextLetter(Token):
    context = []
    for letter in Token:
        context.append(stoi[letter])

    context = np.array([context])
    prob = model.Forward(context)

    letterNum = rng.choice(VocabSize,p = prob[0])
    
    return itos[letterNum]


ask()