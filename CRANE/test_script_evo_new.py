from src.classes import ConvGRU
import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from test_tools.visual_tools import *
from test_tools.ML_tools import *
from test_tools.data_tools import *
import sys
sys.path.insert(0,"..")
from utilities.PFC import PFC_energy_density_PSEUDO,get_amplitudes_pseudo, FFT_filter, convolute_PSEUDO
from utilities.PFC_classes import PFC_hex
import shutil
import time
from datetime import datetime

#Program parameters
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, help="STRING: name of the folder inside \'train_logs/\' in which the results of a training are stored")
parser.add_argument("--test_file_name", type=str, help="STRING: name of the .txt file where there are the paths of the evolutions of the test set")
parser.add_argument("--width", type=int, help="INT: width of the cell")
parser.add_argument("--steps", type=int, help="INT: number of points used for each axis")
parser.add_argument("--correct", type= int, help="INT: apply (1) or not (0) the 1.002 correction to the simulation cell")
parser.add_argument("--epsilon", type= float, help="FLOAT: value of the phenomenological temperature parameter")
parser.add_argument("--dual", type=int, default = 0, help="INT: choose (1) or not (0) to apply dual symmetry")
parser.add_argument("--sharp", type=int, default = 0, help="INT: choose (1) or not (0) to apply sharpness")
parser.add_argument("--noise", type=int, default = 0, help="INT: choose (1) or not (0) to apply noise")
parser.add_argument("--save_evo", type=int, default = 0, help="INT: choose (1) or not (0) to save the evolution")
parser.add_argument("--save_path", type=str, help="STRING: path where to save the data about the test")
parser.add_argument("--number_of_frames", type=int, help="INT: number of frames for each evolution inside the test set")
parser.add_argument("--number_of_evolutions", type=int, help="INT: number of evolutions inside the test set")
parser.add_argument("--field_to_evaluate",default="psi", type=str, help="STRING: field to perform the analysis on")
parser.add_argument("--coarse", type=int,default=0, help="INT: apply (1) or not (0) coarse graining to the field")
args = parser.parse_args()


#Date information
now = datetime.now()
hour = now.hour
minute = now.minute
year = now.year
month = now.month
day = now.day

start = time.time()

#If the destination directory does not exist, create a new one
if(not(os.path.exists(args.save_path))):
    os.mkdir(args.save_path)

#write last command used to history log
with open(args.save_path + '/command_history.log', 'a') as f:
    f.write("{}/{}/{}, {}:{}\t".format(day, month, year, hour, minute) + ' '.join(sys.argv) + '\n')

#Prepare results file
with open(args.save_path +"/results.txt", "w") as f:
    pass

if(args.dual):
    print("Applying Z2 symmetry to the test set")
if(args.sharp):
    print("Applying sharpness to the test set")
if(args.noise):
    print("Applying gaussian noise to the test set")

#SCRIPT FOR PERFORMING TESTS ON THE OUTPUT MODELS OF CRANE: this script "test_script_evo.py", must be inside the CRANE folder. proivded a given file it outputs at the end the mean loss over the whole test-set
#Choose the model class used for evolution prediction
model_class = ConvGRU
num_predict = args.number_of_frames-1
#Get the optimal model
model = compare_losses("train_logs/" + args.model_name, model_class, args.save_path +"/results.txt",device="cpu",apply_div=False)
#Get the dataloader associated to the test set
dataloader = get_dataloader(args.test_file_name)
model.make_div_filters(torch.zeros(1,device="cpu"))
model.eval()#IMPORTANT: The model must be set to evaluation mode

#Set up the arrays to store test data
#LOSS ON DENSITY FIELD PSI
loss = []
loss_MAE = []

#LOSS FUNCTIONS: the analyzed loss function are the MSE and MAE ones
loss_fn = nn.MSELoss()
loss_abs = nn.L1Loss()

count = 0
width = args.width
if(args.correct):
    width = 1.002*width

#SIMULATION BOX DATA: width, number of points, meshgrid, unit cell size, discretization and wavevectors squared
y, x = np.meshgrid(np.linspace(0, width, args.steps), np.linspace(0, width, args.steps))
a0 = 7
dx = width/(args.steps)
dy=dx #the same spacing is used in both directions

kernel = np.exp((-(x-width/2)**2-(y-width/2)**2)/(2*a0**2))/(2*np.pi*a0**2)

q = 2*np.pi*np.fft.fftfreq(args.steps,dx)
qx = np.zeros((args.steps,args.steps))
qy = np.zeros((args.steps,args.steps))
q2 = np.zeros((args.steps,args.steps))

for i in range(args.steps):
    for j in range(args.steps):
        qx[i,j] = q[i]
        qy[i,j] = q[j]
        q2[i,j] = q[i]**2 + q[j]**2

#torch.no_grad() activates inference mode, deactivating those operations which are not linked to evaluation (for example the computation of gradients and related operations)

PFC_true = PFC_hex(args.steps,args.epsilon)
PFC_pred = PFC_hex(args.steps,args.epsilon)

with torch.no_grad():
    #REMEMBER: "feature" is a five dimensional tensor. when printing the shape (feature.shape), we get a torch tensor. The second dimension is the number of frames in the feature, which is the data that we feed into our model, while the last two are the resolution, so the number of pixel on each side (should be equal for square grid simulations)
    max_MSE = []
    max_MSE_frame = []
    max_MAE = []
    max_MAE_frame = []

    tot_energy_diff = np.zeros((args.number_of_frames))
    tot_IoU = np.zeros((args.number_of_frames))

    #Perform the same analyss for every feature (ie: for every evolution) in the test set
    for feature in dataloader:
            #Directory for predicted evolution
            evolution_directory = args.save_path+"/evo_{}".format(count)
            if(not(os.path.exists(evolution_directory))):
                os.mkdir(evolution_directory)

            evolution_directory_pred = evolution_directory+"/pred"
            if(not(os.path.exists(evolution_directory_pred))):
                os.mkdir(evolution_directory_pred)

            evolution_directory_true = evolution_directory+"/true"
            if(not(os.path.exists(evolution_directory_true))):
                os.mkdir(evolution_directory_true)

            #Here we predict the future evolution of the system, and we input a feature tensor consisting only of the first frame (the "true one" from the test set) and we tell the model to predict the following "num_predict" frames.
            new_feature = []
            for i in range(feature.shape[1]):
                PFC_true.set_profile(feature[0,i,0,...])
                toappend=[]
                if(args.field_to_evaluate=="stress00"):
                    toappend = PFC_true.micro_elasticity(0,0,qx,qy,q2)
                elif(args.field_to_evaluate=="stress01"):
                    toappend = PFC_true.micro_elasticity(0,1,qx,qy,q2)
                elif(args.field_to_evaluate=="stress10"):
                    toappend = PFC_true.micro_elasticity(1,0,qx,qy,q2)
                elif(args.field_to_evaluate=="stress11"):
                    toappend = PFC_true.micro_elasticity(1,1,qx,qy,q2)

                if(args.coarse):
                    new_feature.append([convolute_PSEUDO(toappend,kernel).tolist()])
                else:
                    new_feature.append([toappend.tolist()])

            feature = torch.tensor(new_feature).unsqueeze(0)

            #Data manipulation
            if(args.dual):
                feature = apply_dual(feature)
            if(args.sharp):
                feature = apply_sharpness(feature)
            if(args.noise):
                feature = apply_noise(feature)

            pred = model(feature[:,0:1,:,:,:],future=(num_predict))

            shutil.copy(args.test_file_name, args.save_path+"/"+args.test_file_name)
            if(args.save_evo):
                #Copy test file
                print("saving single evolution in: " + args.save_path)

                #Save first frame (the one of the true evolution)
                np.save(evolution_directory_pred+"/frame_{}.npy".format(0),feature[0,0,0,:,:].numpy())

                #Save all the other frames
                for i in range(pred.shape[1]):
                    np.save(evolution_directory_pred+"/frame_{}.npy".format(i+1),pred[0,i,0,:,:].numpy())

                for i in range(feature.shape[1]):
                    np.save(evolution_directory_true+"/frame_{}.npy".format(i),feature[0,i,0,:,:].numpy())
            else:
                print("not saving")

            frame_loss = []
            frame_loss_abs = []
            fr = []
            IoU_compare = []
            min_real = []
            max_real = []
            min_pred = []
            max_pred = []

            for i in range(pred.shape[1]):
                fr.append(i)
                feature_frame = feature[0,i+1,0,...]
                pred_frame = pred[0,i,0,...]

                frame_loss.append(loss_fn(feature_frame,pred_frame))
                frame_loss_abs.append(loss_abs(feature_frame,pred_frame))

                IoU_compare.append(IoU(feature_frame.numpy(),pred_frame.numpy()))

                min_real.append(torch.min(feature_frame))
                max_real.append(torch.max(feature_frame))
                min_pred.append(torch.min(pred_frame))
                max_pred.append(torch.max(pred_frame))

            #Evaluation of maxima of the loss for the MSE and MAE losses
            max_MSE.append(max(frame_loss))
            max_MAE.append(max(frame_loss_abs))
            max_MSE_frame.append(frame_loss.index(max_MSE[-1]))
            max_MAE_frame.append(frame_loss_abs.index(max_MAE[-1]))
            '''
            if(not(os.path.exists(args.save_path + "/evo_{}".format(count)))):
                os.mkdir(args.save_path + "/evo_{}".format(count))
            '''
            make_plot(fr, [frame_loss,frame_loss_abs], "#frame", "", ["MSE(t)","MAE(t)"], 1, args.save_path + "/evo_{}".format(count), "losses")

            make_plot(fr, [min_pred,min_real], "#frame", "", ["min_pred(t)","min_true(t)"], 0, args.save_path + "/evo_{}".format(count), "min")
            make_plot(fr, [max_pred,max_real], "#frame", "", ["max_pred(t)","max_true(t)"], 0, args.save_path + "/evo_{}".format(count), "max")
            make_plot(fr, [IoU_compare], "#frame", "", ["IoU(t)"], 0, args.save_path + "/evo_{}".format(count), "IoU")

            tot_IoU += np.array(IoU_compare)

            print("\tmean frame loss (MSE): {:.3E}".format(np.mean(frame_loss)))
            print("\tmean frame loss (MAE): {:.3E}".format(np.mean(frame_loss_abs)))

            count+=1
            print("test evolution #{}, elapsed: {:.2f}".format( count,time.time()-start))

mloss = np.mean(loss)
mloss_MAE = np.mean(loss_MAE)
print("Loss mean (field) on the test set (MSE): " + str(mloss))
print("Loss mean (field) on the test set (MAE): " + str(mloss_MAE))

make_plot(fr, [tot_IoU/args.number_of_evolutions], "#frame", "", ["<IoU>(t)"], 0, args.save_path, "IoU_avg")

make_hist([max_MSE],args.save_path, "/max_MSE.png","maximum MSE",'MSE_{{max}}','MSE_{{max}}',"occurrencies")
make_hist([max_MAE],args.save_path, "/max_MAE.png","maximum MAE",'MAE_{{max}}','MAE_{{max}}',"occurrencies")
make_hist([max_MSE_frame],args.save_path, "/max_MSE_frame.png","location of max MSE",'t_{{MSE_{{max}}}}','t_{{MSE_{{max}}}}',"occurrencies")
make_hist([max_MAE_frame],args.save_path, "/max_MAE_frame.png","location of max MAE",'t_{{MAE_{{max}}}}','t_{{MAE_{{max}}}}',"occurrencies")

with open(args.save_path +"/results.txt", "a") as f:
    print("Loss mean on the test set (MSE): " + str(mloss), file = f)
    print("Loss mean on the test set (MAE): " + str(mloss_MAE), file = f)
