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
import scipy

#Date information
now = datetime.now()
hour = now.hour
minute = now.minute
year = now.year
month = now.month
day = now.day

start = time.time()

#This code perform a convergence study in dx. The fixed parameters are constants of the PFC model (version #2). The width of the domain is kept constant, while
#"steps_to_test" is the number of collocation points to test
#python test_PFC_v2_dx.py --timestep 0.01 --width 128 --steps_to_test 128 256 394 --t_stop 50 --number_of_frames 20 --n_seeds 5
parser = argparse.ArgumentParser()
#PFC parameters
parser.add_argument("--lambd",type=float,default = 0.6)
parser.add_argument("--kappa",type=float, default = 0.46)
parser.add_argument("--delta",type=float, default = 1)
parser.add_argument("--beta",type=float, default = 0.66)
parser.add_argument("--correct",type=int, default = 0)
parser.add_argument("--base_state",type=float, default = 0.849)
parser.add_argument("--mult",type=float, default = 4*np.pi/np.sqrt(3))

#convergence study parameters
parser.add_argument("--timestep",type=float)
parser.add_argument("--width",type=int)
parser.add_argument("--steps_to_test", nargs='+', type=int)
parser.add_argument("--t_stop",type=int)
parser.add_argument("--number_of_frames",type=int)
parser.add_argument("--save_dir",type=str)
parser.add_argument("--n_seeds",type=int)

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
with open(args.save_dir + "/results.txt", "w") as f:
    pass
width = args.width

#CORRECTS THE WIDTH OF THE SIMULATION BOX (USEFUL FOR STRESS COMPUTATION, OTHERWISE CAN BE LEFT OUT)
if(args.correct):
    width = args.width * 1.002
#space grid

dt = args.timestep
energies = []
maxima = []
minima = []
labels = []
compare = []
Errors = []
steps_to_test = args.steps_to_test
dxs = []
reference_evo =[]

direc = args.save_dir

if(not(os.path.isdir(direc))):
    print("creating and writing in " + direc)
    os.mkdir(direc)

#PARAMETERS USEFUL FOR THE DEFINITION OF THE INITIAL STATE, TAKEN FROM: 
#https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
c1 = 1
c2 = 1
c3 = 16
c4 = -20

if(args.base_state > 0.5 + np.sqrt(0.25-1.25*(args.lambd-args.kappa)-1.0/16.0)):
    BPlus = (2*args.delta-4*args.base_state)*c1/5
    BMinus = (2*args.delta-4*args.base_state)*c1/5
elif(args.base_state < 0.5 - np.sqrt(0.25-1.25*(args.lambd-args.kappa)-1.0/16.0)):
    BPlus = (2*args.delta-4*args.base_state)*c1/5
    BMinus = (2*args.delta-4*args.base_state)*c1/5
else:
    BPlus = ((2*args.delta-4*args.base_state)*c1+2*np.sqrt((args.delta**2)*c2+c3*args.delta*args.base_state+c4*(args.lambd-args.kappa)-c3*(args.base_state**2)))
    BMinus = ((2*args.delta-4*args.base_state)*c1-2*np.sqrt((args.delta**2)*c2+c3*args.delta*args.base_state+c4*(args.lambd-args.kappa)-c3*(args.base_state**2)))

if(args.base_state>args.delta/2):
    B = BMinus
else:
    B = BPlus

mod = B/2 #Here I divide by two and not by four as I initialize the field using cosines instead of exponentials
print("amplitude: {}".format(mod))

check_norm = False
if(args.mode.endswith("-N")):
    check_norm = True

if(check_norm):
    print("checking norm")
else:
    print("not checking norm")

for ind in range(len(steps_to_test)):
    steps = steps_to_test[ind]
    PFC_obj = PFC_hex_v2(steps,args.lambd,args.kappa,args.delta)
    #create a grid centered at the origin
    x_arr = np.linspace(0, width, steps) - width/2
    y_arr = np.linspace(0, width, steps) - width/2

    y, x = np.meshgrid(x_arr, y_arr)
    if(ind == 0):
        x_fine = x_arr
        y_fine = y_arr

    dx = width/(steps)
    dxs.append(dx)
    dy=dx #the same spacing is used in both directions

    print("\tusing width={}, steps={}, dx=dy={}".format(width,steps,dx))

    #frequencies
    q = 2*np.pi*np.fft.fftfreq(steps,dx)
    qx = np.zeros((steps,steps))
    qy = np.zeros((steps,steps))
    q2 = np.zeros((steps,steps))

    for i in range(steps):
        for j in range(steps):
            qx[i,j] = q[i]
            qy[i,j] = q[j]
            q2[i,j] = q[i]**2 + q[j]**2

    #choose whether to use randomly placed seeds, one seed at the center, a grain boundary (two seeds at the same y coordiate, with different x coordinate or load
    #a state from an npy file
    if(args.mode.startswith("rand")):
        PFC_obj.init_random_crystal_seeds(args.base_state,mod,x,y,steps,width,args.n_seeds,args.mult)
    elif(args.mode.startswith("center")):
        PFC_obj.init_crystal_seed_center(args.base_state,mod,x,y,steps,width,args.angle,args.mult)
    elif(args.mode.startswith("GB")):
        PFC_obj.init_profile(args.base_state,mod,x,y,steps,[[width*(2.0/6.0),width/2],[width*(4.0/6.0),width/2]],[-args.angle,args.angle],args.mult)
    elif(args.mode.startswith("load")):
        PFC_obj.set_profile(np.load(args.profile_to_load))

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
    print_info = int(Nt_stop/10)

    dir_steps = direc + "/steps_{}".format(steps)#Directory used to store the single evolution

    #If does not exist, it is created, otherwise the old content is deleted before beginning the simulation
    if(not(os.path.isdir(dir_steps))):
        print("\tcreating and writing in " + dir_steps)
        os.mkdir(dir_steps)

    while(count<=Nt_stop):
        if(count%n_frames==0):
            print("\tSaving frame #{}, at t={}".format(n,t))
            if(check_norm):
                if(ind==0):
                    reference_evo.append(PFC_obj.psi)
                else:
                    #Here we interpolate the simulation with respect to the reference value of dx so that they can be compared and the error can be computed
                    interp_func = scipy.interpolate.RegularGridInterpolator((x_arr,y_arr),PFC_obj.psi,method='linear',bounds_error = 'false',fill_value=np.nan)#controlla la fill value: nan potrebbe fare casini
                    psi_coarse_on_fine = interp_func((x_fine,y_fine))
                    compare = psi_coarse_on_fine - reference_evo[n]
                    Error.append(np.linalg.norm(compare,1))

            #Relevant quantities to study (energy, global extrema and average)
            energy.append(np.mean(PFC_obj.energy_density(q2)))
            avg.append(np.mean(PFC_obj.psi))
            mins.append(np.min(PFC_obj.psi))
            maxs.append(np.max(PFC_obj.psi))
            np.save(dir_steps + "/frame_{}.npy".format(n),PFC_obj.psi)
            times.append(t)
            n+=1
        if((count)%(print_info)==0):
            print("\tstep #{}/{}, average: {:.5f}, energy: {:.5f}, min: {:.5f}, max: {:.5f}, Elapsed: {:.2f}s".format(count, Nt_stop, avg[-1], energy[-1], np.min(PFC_obj.psi), np.max(PFC_obj.psi),time.time()-start))

        PFC_obj.update(dt,args.beta,q2)#si puo vedere se spostare questo eventualmente all'inizio del loop, per evitare di salvare informazioni su uno stato iniziale non proprio perfetto (vedi il gradino di energia che cé al primo step nel test a epsilon diversi)'
        count+=1
        t+=dt
    #to compare relevant quantities between the different values of dx
    energies.append(energy)
    maxima.append(maxs)
    minima.append(mins)
    if(ind!=0 and check_norm):
        Errors.append(Error)
    labels.append(r'N={}$'.format(width,steps))

    #save, for reference, difference between initial energy and final energy
    with open(args.save_dir + "/results.txt", "a") as f:
        print(r'$\L={}, \N={}, |F[\psi(t_N)] - F[\psi(t_1)]| = {}$'.format(width,steps,abs(energy[-1]-energy[1])),file=f)
    print("Elapsed: {:.2f}s".format(time.time()-start))

#Here I use a function from my plotting library (there might be conflicts between different versions)
make_plot(times,energies,r'$t$',r'$F[\psi]$',labels,1,args.save_dir,"total_energy")
make_plot(times,maxima,r'$t$',r'$max(\psi)$',labels,1,args.save_dir, "maxima")
make_plot(times,minima,r'$t$',r'$min(\psi)$',labels,1,args.save_dir, "minima")

if(check_norm):
    make_plot(times,Errors,r'$t$',r'$E(t;\Delta x)$',labels[1:],1,args.save_dir, "Errors")

    final_error = [err[-1] for err in Errors]
    print(final_error)
    print(dxs[1:])
    make_plot(dxs[1:],[final_error],r'$\Delta x$',r'$E(t,\Delta x)$',[r'$t={}$'.format(args.t_stop)],1,args.save_dir,"Error_vs_dx")
print("Elapsed: {:.2f}s".format(time.time()-start))
