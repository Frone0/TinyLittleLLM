def ReadData():
    global Data
    Data = open("DataSet.txt", encoding="utf-8").read().replace("\x07", "")
    LenghtOfTraining = int(len(Data) * 0.9)


    return  Data[:LenghtOfTraining],Data[LenghtOfTraining:]


def MakeDictOfChars(Data):
    chars =  sorted(set(Data))
    DictStoI = {}
    DictItoS = {}

    for i, letter in enumerate(chars):
        DictStoI[letter] = i
        DictItoS[i] = letter

    return DictStoI,DictItoS



    
    
