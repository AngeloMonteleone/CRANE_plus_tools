import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from PIL import Image
import argparse
import sys
import json
import time
import os
sys.path.insert(0,"..")
from utilities.PFC_classes import PFC_hex_v2
sys.path.insert(0,"../CRANE")
from test_tools.visual_tools import make_plot
from datetime import datetime

#Date information
now = datetime.now()
hour = now.hour
minute = now.minute
year = now.year
month = now.month
day = now.day

start = time.time()
#This code perform a convergence study in dt. The fixed parameters are constants of the PFC model (version #2). The width of the domain is kept constant, while
#"dt_to_test" is array of different timesteps to be tested
parser = argparse.ArgumentParser()
#PFC parameters
parser.add_argument("--lambd",type=float,default = 0.6)
parser.add_argument("--kappa",type=float, default = 0.46)
parser.add_argument("--delta",type=float, default = 1)
parser.add_argument("--beta",type=float, default = 0.66)#Note that beta is the name given to the coefficient multiplying the chemical potential in the allen-cahn formulation, while in the cahn-hilliard one it is the mobility, but the role is the same
parser.add_argument("--correct",type=int, default = 0)
parser.add_argument("--base_state",type=float, default = 0.849)
parser.add_argument("--mult",type=float, default = 4*np.pi/np.sqrt(3))

#convergence study parameters
parser.add_argument("--width",type=int)
parser.add_argument("--steps",type=int)
parser.add_argument("--t_stop",type=int)
parser.add_argument("--dt_to_test", nargs='+', type=float)
parser.add_argument("--number_of_frames",type=int)
parser.add_argument("--save_dir",type=str)
parser.add_argument("--n_seeds",type=int, default = 1)

parser.add_argument("--mode", type=str, default = "rand")
#needed if "mode" is set to "GB"
parser.add_argument("--angle",type=float, default = 0)
#needed if "mode" is set to "load"
parser.add_argument("--profile_to_load", type=str, default = "")
args = parser.parse_args()

#FILE AND DIRECTORY INFORMATION
if(not(os.path.isdir(args.save_dir))):
    print("creating and writing in " + args.save_dir)
    os.mkdir(args.save_dir)
else:
    print("writing in " + args.save_dir)

#SAVE INPUT TO COMMAND LOG FILE
with open(args.save_dir + '/command_history.log', 'a') as f:
    f.write("{}/{}/{}, {}:{}\t".format(day, month, year, hour, minute) + ' '.join(sys.argv) + '\n')

#write command arguments as a JSON dictionary
with open(args.save_dir + '/last_args.json', 'w') as f:
    json.dump(vars(args), f, indent = 4)

width = args.width

#CORRECTS THE WIDTH OF THE SIMULATION BOX (USEFUL FOR STRESS COMPUTATION, OTHERWISE CAN BE LEFT OUT)
if(args.correct):
    width = args.width * 1.002

dx = width/(args.steps)
#if("-square" in args.mode):
dy=dx #the same spacing is used in both directions

#frequencies
q = 2*np.pi*np.fft.fftfreq(args.steps,dx)
qx = np.zeros((args.steps,args.steps))
qy = np.zeros((args.steps,args.steps))
q2 = np.zeros((args.steps,args.steps))

for i in range(args.steps):
    for j in range(args.steps):
        qx[i,j] = q[i]
        qy[i,j] = q[j]
        q2[i,j] = q[i]**2 + q[j]**2

#PARAMETERS USEFUL FOR THE DEFINITION OF THE INITIAL STATE, TAKEN FROM: 
#https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
y, x = np.meshgrid(np.linspace(0, width, args.steps) - args.width/2, np.linspace(0, width, args.steps) - args.width/2)
c1 = 1
c2 = 1
c3 = 16
c4 = -20
B = ((2*args.delta-4*args.base_state)*c1+2*np.sqrt((args.delta**2)*c2+c3*args.delta*args.base_state+c4*(args.lambd-args.kappa)-c3*(args.base_state**2)))
PFC_obj = PFC_hex_v2(args.steps,args.lambd,args.kappa,args.delta)
mod = B/2 #Here I divide by two and not by four as I initialize the field using cosines instead of exponentials
print("amplitude: {}".format(mod))

fig_g = plt.figure()
ax_g = fig_g.add_subplot()
ax_g.grid()

dts = args.dt_to_test
#choose whether to use randomly placed seeds, one seed at the center, a grain boundary (two seeds at the same y coordiate, with different x coordinate or load
#a state from an npy file
if(args.mode.startswith("rand")):
    PFC_obj.init_random_crystal_seeds(args.base_state,mod,x,y,args.steps,width,args.n_seeds,args.mult)
elif(args.mode.startswith("center")):
    PFC_obj.init_crystal_seed_center(args.base_state,mod,x,y,args.steps,width,args.angle,args.mult)
elif(args.mode.startswith("GB")):
    PFC_obj.init_profile(args.base_state,mod,x,y,args.steps,[[width*(2.0/6.0),width/2],[width*(4.0/6.0),width/2]],[-args.angle,args.angle],args.mult)
elif(args.mode.startswith("load")):
    PFC_obj.set_profile(np.load(args.profile_to_load))

check_norm = False
if(args.mode.endswith("-N")):
    check_norm = True

if(check_norm):
    print("checking norm")
else:
    print("not checking norm")

init_state = PFC_obj.psi
#a0=7
#kernel = np.exp((-(x-width/2)**2-(y-width/2)**2)/(2*a0**2))/(2*np.pi*a0**2)

energies = []
maxima = []
minima = []
labels = []
Errors = []

reference_evo =[]

with open(args.save_dir + "/results.txt", "w") as f:
    pass

for ind in range(len(dts)):
    dt = dts[ind]
    dt_ratio = int(dt/dts[0])#NOTA: per poter fare bene il paragone con la prima evoluyione, tutti gli altri dt devono essere un multiplo del primo valore testato
    print("dt={}s\n".format(dt))
    print("ratio to reference evolution: {}".format(dt_ratio))
    count = 0

    energy = []
    mins = []
    maxs = []
    avg = []
    times = []
    Error = []

    t = 0
    n = 0

    Nt_stop = int(args.t_stop/dt)
    n_frames = int(Nt_stop/args.number_of_frames)
    print_info = int(Nt_stop/200)
    print("number of steps to do: {}".format(Nt_stop))
    print("number of steps between each save: {}".format(n_frames))
    print("number frames between each log: {}".format(print_info))

    PFC_obj.set_profile(init_state)

    dir_dt = args.save_dir + "/evo_{}".format(dt)#Directory used to store the single evolution

    #If does not exist, it is created
    if(not(os.path.isdir(dir_dt))):
        print("\tcreating and writing in " + dir_dt)
        os.mkdir(dir_dt)

    while(count<=Nt_stop):
        if(count%n_frames==0):
            print("\tSaving frame #{}, at t={}".format(n,t))
            if(ind==0):
                reference_evo.append(PFC_obj.psi)
            else:
                compare = PFC_obj.psi - reference_evo[n]
                Error.append(np.linalg.norm(compare,1))
            #print("\tcurrent time: {}, time of compared frame in the first evolution: {}".format(t,n*count*dt_ratio*dts[0]))

            #Relevant quantities to study (energy, global extrema and average)
            energy.append(np.mean(PFC_obj.energy_density(q2)))#Non sono sicuro se ci vada dx*dy o meno
            avg.append(np.mean(PFC_obj.psi))
            mins.append(np.min(PFC_obj.psi))
            maxs.append(np.max(PFC_obj.psi))
            np.save(dir_dt + "/frame_{}.npy".format(n),PFC_obj.psi)
            times.append(t)
            
            n+=1
        if((count)%(print_info)==0):
            print("\tstep #{}/{}, average: {:.5f}, energy: {:.5f}, min: {:.5f}, max: {:.5f}, Elapsed: {:.2f}s".format(count, Nt_stop, avg[-1], energy[-1], np.min(PFC_obj.psi), np.max(PFC_obj.psi),time.time()-start))

        PFC_obj.update(dt,args.beta,q2)#si puo vedere se spostare questo eventualmente all'inizio del loop, per evitare di salvare informazioni su uno stato iniziale non proprio perfetto (vedi il gradino di energia che cé al primo step nel test a epsilon diversi)'
        count+=1
        t+=dt
    if(ind!=0):
        Errors.append(Error)

    #to compare relevant quantities between the different values of dx
    energies.append(energy)
    maxima.append(maxs)
    minima.append(mins)
    labels.append(r'$\Delta t={}$'.format(dt))

    #save, for reference, difference between initial energy and final energy
    with open(args.save_dir + "/results.txt", "a") as f:
        print(r'$dt={}, |F[\psi(t_N)] - F[\psi(t_1)]| = {}$'.format(dt,abs(energy[-1]-energy[1])),file=f)

    print("Elapsed: {:.2f}s".format(time.time()-start))

#Here I use a function from my plotting library (there might be conflicts between different versions)
make_plot(times,energies,r'$t$',r'$F[\psi]$',labels,1,args.save_dir,"total_energy",1)
make_plot(times,maxima,r'$t$',r'$max(\psi)$',labels,1,args.save_dir, "maxima",1)
make_plot(times,minima,r'$t$',r'$min(\psi)$',labels,1,args.save_dir, "minima",1)
make_plot(times,Errors,r'$t$',r'$E(t,\Delta t)$',labels[1:],1,args.save_dir, "Errors",1)

final_error = [err[-1] for err in Errors]
print(final_error)
print(dts[1:])
make_plot(dts[1:],[final_error],r'$\Delta t$',r'$E(t,\Delta t)$',[r'$t={}$'.format(args.t_stop)],1,args.save_dir,"Error_vs_dt",1)
print("Elapsed: {:.2f}s".format(time.time()-start))
