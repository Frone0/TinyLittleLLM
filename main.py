import Transformer as trans
import Paths
import os 

print("Welcome to TinyMicroLLM\n")


def menu():
    while(True):
        print("Input 1 to start the model")
        print("It will load the trained model or if there is no one will start the training")
        print("Input 2 to delete the saved model")
    
        UserAnswer = input("Input: ")

        if(UserAnswer != "1" and UserAnswer != "2"):
            print("Wrong input!")
            continue

        
        if UserAnswer == "1":
            trans.start()
        
        if UserAnswer == "2":
            if os.path.exists(Paths.SavePath("model.pt")):
                os.remove(Paths.SavePath("model.pt"))


menu()
