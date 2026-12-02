import torch
import MLPTorch
import Dataset as data
import numpy as np
import torch.nn.functional as F

N = 3
seed = 42


TrainData, TestData = data.ReadData()
stoi, itos , VocabSize = data.MakeDictOfChars(TrainData)

X_train,Y_train = data.MakeContext(TrainData,stoi,N)

X_train = torch.tensor(X_train)
Y_train = torch.tensor(Y_train)

X_Test,Y_Test = data.MakeContext(TestData,stoi,N)
X_Test = torch.tensor(X_Test)
Y_Test = torch.tensor(Y_Test)

model = MLPTorch.MLP(VocabSize,N,25,250,seed)

def Train():
    for i in range(30000):
        idx = torch.randint(0, len(X_train), (100,))

        logits = model.Forward(X_train[idx])
        loss = model.loss(logits,Y_train[idx])
        loss.backward()

        if(i < 10000):
             lr = 0.1
        elif(i < 20000):
            lr = 0.01
        else:
            lr = 0.003
            
        model.Update(lr)

        if(i % 1000 == 0):
             print(loss.item())
    check()

def check():
    with torch.no_grad():
        logits = model.Forward(X_Test)
        loss = model.loss(logits,Y_Test)
        print("Test: ")
        print(loss.item())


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
    with torch.no_grad():
        context = []
        for letter in Token:
            context.append(stoi[letter])
    
        context = torch.tensor([context])
        logits = model.Forward(context)
        prob = F.softmax(logits, dim=1)
        
        letterNum = torch.multinomial(prob[0], 1).item()
        return itos[letterNum]
    
Train()
ask()