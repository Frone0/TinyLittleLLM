

def MakeListsOfTestData(TestData):
    Letter = []
    NextLetter = []
    for i in range(len(TestData) - 1):

        Letter.append(TestData[i])
        NextLetter.append(TestData[i + 1])

    return Letter, NextLetter