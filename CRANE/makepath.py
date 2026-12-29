import os
import argparse
import numpy as np
import sys
from datetime import datetime

#This code produces txt files, containing the location of the elements of the dataset, to be used with the CRANE code

now = datetime.now()  # Get current local date and time
hour = now.hour       # Extract hour (0-23)
minute = now.minute   # Extract minute (0-59)
year = now.year
month = now.month
day = now.day

parser = argparse.ArgumentParser()
#number of evolution in the training, validation and test set
parser.add_argument("--train", type=int)
parser.add_argument("--valid", type=int)
parser.add_argument("--test", type=int)

#number of frames to skip
parser.add_argument("--step", type=int)

#randomize the starting frame of the evolution
parser.add_argument("--rand", type=int)

#initial portion of the location of the data.The data must be stored along the lines of
'''
data/mydata/evo_0
    data/mydata/evo_0/frame_0.npy
    data/mydata/evo_0/frame_1.npy
    data/mydata/evo_0/frame_2.npy
    .
    .
    .
data/mydata/evo_1
    data/mydata/evo_1/frame_0.npy
    data/mydata/evo_1/frame_1.npy
    data/mydata/evo_1/frame_2.npy
    .
    .
    .
data/mydata/evo_2
    data/mydata/evo_2/frame_0.npy
    data/mydata/evo_2/frame_1.npy
    data/mydata/evo_2/frame_2.npy
    .
    .
    .
'''
#then --path would take the value "data/mydata/evo_" upon execution of this program
parser.add_argument("--path", type=str)
parser.add_argument("--num_frames", type=int)
parser.add_argument("--window_size", type=int)
#suffix to append to the files (for naming and storing purposes)
parser.add_argument("--suffix", type=str)

args = parser.parse_args()

string = ""
base_path = args.path
num_train =args.train
num_valid = args.valid
num_test = args.test
step = args.step
rand = args.rand
num_frames = args.num_frames
window_size = args.window_size

if(window_size>num_frames):
    print("window size acnnot be grater than the number of frames")
num_evols = num_train + num_valid + num_test

arr=np.array([])

#write last command used to history log
with open('command_history.log', 'a') as f:
    f.write("{}/{}/{}, {}:{}\t".format(day, month, year, hour, minute) + ' '.join(sys.argv) + '\n')

with open("train_file{}.txt".format(args.suffix),"w") as f:
    f.write("")

#training set elements
for i in range(num_train):
    #print(base_path+str(i))
    if(rand):
        arr = sorted(np.random.choice(num_frames+1,size=rand,replace=False))
    else:
        diff = num_frames - window_size
        rand_start = np.random.randint(0, diff) if diff!=0 else 0
        arr = range(rand_start,rand_start+window_size+1,step)
    for j in arr:
        string+= base_path+str(i)+"/frame_"+str(j)+".npy "
    string+="\n"
    with open("train_file{}.txt".format(args.suffix),"a") as f:
        f.write(string)
    print(string)
    string=""

with open("valid_file{}.txt".format(args.suffix),"w") as f:
    f.write("")

#validation set elements
for i in range(num_train,num_evols-num_test):
    #print(base_path+str(i))
    if(rand):
        arr = sorted(np.random.choice(num_frames+1,size=rand,replace=False))
    else:
        arr = range(0,num_frames+1,step)
    for j in arr:
        string+= base_path+str(i)+"/frame_"+str(j)+".npy "
    string+="\n"
    with open("valid_file{}.txt".format(args.suffix),"a") as f:
        f.write(string)
    print(string)
    string=""

with open("test_file{}.txt".format(args.suffix),"w") as f:
    f.write("")

#testset elements
for i in range(num_evols-num_test,num_evols):
    #print(base_path+str(i))
    if(rand):
        arr = sorted(np.random.choice(num_frames+1,size=rand,replace=False))
    else:
        arr = range(0,num_frames+1,step)
    print(arr)
    for j in arr:
        string+= base_path+str(i)+"/frame_"+str(j)+".npy "
    string+="\n"
    with open("test_file{}.txt".format(args.suffix),"a") as f:
        f.write(string)
    print(string)
    string=""
