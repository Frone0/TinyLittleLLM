import Dataset as data
import Paths
import torch
import Attention 
import torch.nn.functional as F     
import os


HeadSize = 16
EmbSize = 128
BlockSize = 64


TrainData, TestData = data.ReadData()
stoi, itos, VocabSize= data.MakeDictOfChars(TrainData + TestData)

model = Attention.Attention(VocabSize,EmbSize,BlockSize,42,4,4)
optimizer = torch.optim.AdamW(model.params,lr = 0.001)

print("Device:", Attention.device)

def Train():
    TrainIds = data.TextToIds(TrainData,stoi)
    TestIds = data.TextToIds(TestData,stoi)

    for i in range(20000):
        X, Y = data.GetBatch(TrainIds,BlockSize,batchSize=200)

        logits = model.Forward(X.to(Attention.device))
        loss = model.loss(logits,Y.to(Attention.device))
        loss.backward()

        if(i < 12000):
            lr = 0.001
        elif(i < 16000):
            lr = 0.0001
        else:
            lr = 0.00001

        for g in optimizer.param_groups:
            g["lr"] = lr
            
        optimizer.step()
        optimizer.zero_grad()

        if(i % 1000 == 0):
             print(loss.item())

    torch.save(model.params, Paths.SavePath("model.pt"))

    Xtest, Ytest = data.GetBatch(TestIds,BlockSize,batchSize=2000)
    check(Xtest, Ytest)

def check(X_Test,Y_Test):
    with torch.no_grad():
        x = X_Test.to(Attention.device)
        y = Y_Test.to(Attention.device)
        logits = model.Forward(x)
        loss = model.loss(logits,y)
        print("Test: ")
        print(loss.item())


def load():
    loaded = torch.load(Paths.SavePath("model.pt"), map_location=Attention.device)
    for p, saved in zip(model.params, loaded):
        p.data = saved.data

def ask():
    while True:
        print("")
        print("Enter 0 to leave\n")
        FirstWord = input("Input first words: ")
        if FirstWord == "0":
            return   
        Text  = " " * BlockSize + FirstWord
        Generate(Text)


def Generate(FirstWord):
    Token = FirstWord[-BlockSize:]
    LettersAdded = 0
    Text = Token
    
    while True:            
        letter = GetNextLetter(Token)
        print(letter,end = "",flush = True)
        LettersAdded += 1
        Text += letter
        Token = Text[-BlockSize:]
        if(letter == "."):
            return

def GetNextLetter(Token):
    with torch.no_grad():
        context = []
        for letter in Token:
            context.append(stoi[letter])
    
        context = torch.tensor([context]).to(Attention.device)
        logits = model.Forward(context)
        last = logits[0,-1] 
        last = last / 0.8
        prob = F.softmax(last, dim=-1)
        
        letterNum = torch.multinomial(prob, 1).item()
        return itos[letterNum]


def start():
    if os.path.exists(Paths.SavePath("model.pt")):
        load()
    else:
        Train()
    
    ask()