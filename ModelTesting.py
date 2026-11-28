import math


      
def CheckTheModelOnTest(TestData,DictOfSymbols,N,VocabSize):
    SumOfLoses = 0 
    count = 0
    for i in range(len(TestData) - N):

        Token = TestData[i:i + N]  
        RightAnswer =  TestData[i + N]


        DictOfChances = DictOfSymbols.get(Token,{})
        Chances = list(DictOfChances.values())

        SumOfChances = sum(Chances)
        Probability = (DictOfChances.get(RightAnswer,0) + 1) / (SumOfChances + VocabSize)

        loss = -math.log(Probability)

        SumOfLoses += loss
        count += 1

    print(SumOfLoses / count)


