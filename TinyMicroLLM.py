import random
import Dataset 
import ModelTesting as test
import numpy as np

#old with dicts

CountOfSymbols = 1
DictOfSymbols = {"abc" : {"d" : 1}}



TrainData, TestData = Dataset.ReadData()
StoI, ItoS = Dataset.MakeDictOfChars(TrainData + TestData)

VocabSize = len(set(TrainData + TestData))

N = np.zeros((VocabSize,VocabSize), dtype = int)

for i in range(len(TrainData) - CountOfSymbols):
    Firstkey = TrainData[i: i + CountOfSymbols]
    SecondKey = TrainData[i + CountOfSymbols]

    if Firstkey not in DictOfSymbols:
        DictOfSymbols[TrainData[i: i + CountOfSymbols]] = {}


    if SecondKey not in DictOfSymbols[Firstkey]:
        DictOfSymbols[Firstkey][SecondKey] = 1
    else:
        DictOfSymbols[Firstkey][SecondKey] += 1
        N[StoI[Firstkey],StoI[SecondKey]]



print(N[StoI["а"],StoI["н"]])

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
    keys = list(DictOfSymbols[Token].keys())
    Chances = list(DictOfSymbols[Token].values())
    letter = random.choices(keys,Chances)[0]

    
    
    return letter


#test.CheckTheModelOnTest(TestData,DictOfSymbols,CountOfSymbols,VocabSize)
