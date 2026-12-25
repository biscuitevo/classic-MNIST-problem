from Convert_dataset import *
from Test_UserFiles import *
import numpy as np
import math
 

def CalcHiddenLayer(x, w, b):
    z = w @ x + b
    z = np.maximum(0, z) #ReLu
    return z
    
def Softmax(z):
    exp = np.exp(z - np.max(z))
    return exp / np.sum(exp)
    
def CalcOutputLayer(x, w, b):
    z = w @ x + b
    z = Softmax(z)
    return z
    
    
def CalcGradient(g_z, x):
    g_z = np.asarray(g_z)
    x = np.asarray(x)
    
    g_w = np.outer(g_z, x)
    g_b = g_z.copy()
    return g_w, g_b
        
def Epoch(Zinput, w1, b1, w2, b2, woutput, boutput, Answer, speed): #Answer = [1,0,0,0,0,0,0,0,0,0]
    Z1 = CalcHiddenLayer(Zinput, w1, b1)
    Z2 = CalcHiddenLayer(Z1, w2, b2)
    Zoutput = CalcOutputLayer(Z2, woutput, boutput)
    
    g_Zoutput = Zoutput - Answer
    g_woutput, g_boutput = CalcGradient(g_Zoutput, Z2)
    
    a2 = woutput.T @ g_Zoutput
    
    g_Z2 = [0.0] * len(Z2)
    for neuron in range(len(Z2)):
        if (Z2[neuron] <= 0):
            g_Z2[neuron] = 0
        else:
            g_Z2[neuron] = a2[neuron]
    g_w2, g_b2 = CalcGradient(g_Z2, Z1)
    
    a1 = w2.T @ g_Z2
    
    g_Z1 = [0.0] * len(Z1)
    for neuron in range(len(Z1)):
        if (Z1[neuron] <= 0):
            g_Z1[neuron] = 0
        else:
            g_Z1[neuron] = a1[neuron]
    g_w1, g_b1 = CalcGradient(g_Z1, Zinput)
    
    w1 -= speed * g_w1
    w2 -= speed * g_w2
    woutput -= speed * g_woutput

    b1 -= speed * g_b1
    b2 -= speed * g_b2
    boutput -= speed * g_boutput
    
    return w1, b1, w2, b2, woutput, boutput
    
    
def CalcTest(Zinput, w1, b1, w2, b2, woutput, boutput):
    Z1 = CalcHiddenLayer(Zinput, w1, b1)
    Z2 = CalcHiddenLayer(Z1, w2, b2)
    Zoutput = CalcOutputLayer(Z2, woutput, boutput)
    
    return Zoutput
    
    
print("LOADING TRAIN DATASET...")
    
train_dataset = LoadTrainDataset()

w1 = np.random.randn(128, 784) * np.sqrt(2 / 784)
w2 = np.random.randn(64, 128) * np.sqrt(2 / 128)
woutput = np.random.randn(10, 64) * np.sqrt(2 / 64)

b1 = np.zeros(128)
b2 = np.zeros(64)
boutput = np.zeros(10)

speed = 0.003

print("LEARNING...")

for epo in range(2):
    print(f"Epoch {epo}: ", end="", flush=True)
    for i in range(60000):
        if (i%6000 == 0):
            print(f"{int(i/6000)} ", end='', flush=True)
        z = np.array(train_dataset[i].p, dtype=np.float64).flatten()
        Answer = np.zeros(10)
        Answer[train_dataset[i].num] = 1
        w1,b1,w2,b2,woutput,boutput = Epoch(z, w1, b1, w2, b2, woutput, boutput, Answer, speed)
    print(" ")
      
print("LOADING TEST DATASET...")

test_dataset = LoadTestDataset()

print("TESTINNG...")

correctcnt = 0
for i in range(10000):
    z = np.array(test_dataset[i].p, dtype=np.float64).flatten()
    correct = test_dataset[i].num
    pos_answers = CalcTest(z, w1, b1, w2, b2, woutput, boutput)
    max_value = -1
    max_ind = -1
    for i in range (len(pos_answers)):
        if (pos_answers[i] > max_value):
            max_value = pos_answers[i]
            max_ind = i
    if (max_ind == correct):
        correctcnt += 1
print(f"{correctcnt}/10000")

print("Now you can test Model in your own pictures!")

option = "-1"

while (True):
    print ("Now create a black&white picture and save it into 'user_files' dir\nEnter a file name (format: example.png) or '0' for exit:")
    option = input()
    if (option == "0"):
        break
    ImageData = ConvertImage(option)
    z = np.array(ImageData, dtype=np.float64).flatten()
    pos_answers = CalcTest(z, w1, b1, w2, b2, woutput, boutput)
    
    max_value = -1
    max_ind = -1
    for i in range (len(pos_answers)):
        if (pos_answers[i] > max_value):
            max_value = pos_answers[i]
            max_ind = i
    print(f"Model thinks this number is {max_ind} with chances:")
    for i in range(len(pos_answers)):
        print(f"{i}: {round(pos_answers[i], 2)} ", end="", flush=True)
    print(" \n")
    
    