import Dataset as data
import torch
import Attention 
import torch.nn.functional as F     
import os


HeadSize = 16
EmbSize = 128
BlockSize = 64


TrainData, TestData = data.ReadData()
stoi, itos , VocabSize = data.MakeDictOfChars(TrainData)

X_train,Y_train = data.MakeBlocks(TrainData,stoi,BlockSize)
X_Test,Y_Test = data.MakeBlocks(TestData,stoi,BlockSize)


model = Attention.Attention(VocabSize,EmbSize,BlockSize,42,4,4)
optimizer = torch.optim.AdamW(model.params,lr = 0.001)

X_train = torch.tensor(X_train)
Y_train = torch.tensor(Y_train)
X_Test = torch.tensor(X_Test)
Y_Test = torch.tensor(Y_Test)
print("Device:", Attention.device)
logits = model.Forward(X_train[:32].to(Attention.device))
print(logits.shape)

def Train():
    for i in range(10000):
        idx = torch.randint(0, len(X_train), (100,))

        logits = model.Forward(X_train[idx].to(Attention.device))
        loss = model.loss(logits,Y_train[idx].to(Attention.device))
        loss.backward()

        if(i < 6000):
             lr = 0.001
        elif(i < 8000):
            lr = 0.0001
        else:
            lr = 0.00001

        for g in optimizer.param_groups:
            g["lr"] = lr
            
        optimizer.step()
        optimizer.zero_grad()

        if(i % 1000 == 0):
             print(loss.item())

    torch.save(model.params, "model.pt")
    check()

def check():
    with torch.no_grad():
        x = X_Test[:20000].to(Attention.device)
        y = Y_Test[:20000].to(Attention.device)
        logits = model.Forward(x)
        loss = model.loss(logits,y)
        print("Test: ")
        print(loss.item())


def load():
    loaded = torch.load("model.pt", map_location=Attention.device)
    for p, saved in zip(model.params, loaded):
        p.data = saved.data

def ask():
    while True:
        FirstWord = input("Input first words: ")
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
        prob = F.softmax(last, dim=-1)
        
        letterNum = torch.multinomial(prob, 1).item()
        return itos[letterNum]
    
if os.path.exists("model.pt"):
    load()
else:
    Train()

ask()