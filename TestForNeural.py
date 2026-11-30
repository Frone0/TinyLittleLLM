import numpy as np

def MakeListsOfTestData(TestData,StoI): # Make list of current letter and the true next one
    Letter = []
    NextLetter = []

    for i in range(len(TestData) - 1):

        Letter.append(StoI[TestData[i]])
        NextLetter.append(StoI[TestData[i + 1]])

    return np.array(Letter), np.array(NextLetter)