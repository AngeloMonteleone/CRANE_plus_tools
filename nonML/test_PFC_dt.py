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
from utilities.PFC_classes import PFC_hex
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

parser = argparse.ArgumentParser()
parser.add_argument("--epsilon",type=float, default = 0.6, help = "phenomenological temperature")
parser.add_argument("--beta",type=float, default=1, help= "mobility constant")
parser.add_argument("--width",type=int, default=128, help = "domain width")
parser.add_argument("--steps",type=int, default=128, help = "number of points per direction")
parser.add_argument("--correct",type=int, default = 0, help = "correction of the simulation box")
parser.add_argument("--base_state",type=float, default=-0.3, help = "density reference value")
parser.add_argument("--mult",type=float, default = 4*np.pi/np.sqrt(3), help = "moltiplicator used for seed size. Seed size is determined as seed_radius * mult, where mult is set by default as the lattice parameter")
parser.add_argument("--t_stop",type=int, help = "time to stop the simulation at")
parser.add_argument("--dt_to_test", nargs='+', type=float, help= "different values of dt to analyze. NOTE: the different dt bu´must be multiples of the smallest one and also they must provide for an integer number of integration steps to be sure that the code compares the correct things")
parser.add_argument("--number_of_frames",type=int, help = "number of frames to be saved for each simulation")
parser.add_argument("--save_dir",type=str,help = "directory where to save the data for the analyses")
parser.add_argument("--n_seeds",type=int, default = 1, help = "number of seeds to be used. If the mode is set to \"center\" or to \"load\" this parameter is useless")
parser.add_argument("--angle",type=float, default = 0, help = "tilt angle of the seed. USed only in the \"center\" or \"GB\" mode")
#parser.add_argument("--check_stress",type=int)
parser.add_argument("--mode", type=str, default = "rand", help = "mode of the initial state to analyze: random seeds (rand), one seed at the center (center), grain boundary (GB), load profile (load). Add -N as a suffix to study the norm")
parser.add_argument("--profile_to_load", type=str, default = "", help = "profile to be loaded in \"load\" mode")
parser.add_argument("--shape", type=str, help = "shape of the seeds")
parser.add_argument("--modulate", type=int, default=1, help ="use (1) or not (0) the modulation based on the distance from the center of the seed")
parser.add_argument("--p", type=int, default=2, help = "used only for the shape \"L_p\"")
parser.add_argument("--seed_radius", type=int, default=1, help = "radius of each seed")
args = parser.parse_args()

if(not(os.path.isdir(args.save_dir))):
    print("creating and writing in " + args.save_dir)
    os.mkdir(args.save_dir)
else:
    print("writing in " + args.save_dir)

with open(args.save_dir + '/command_history.log', 'a') as f:
    f.write("{}/{}/{}, {}:{}\t".format(day, month, year, hour, minute) + ' '.join(sys.argv) + '\n')

#write command arguments as a JSON dictionary
with open(args.save_dir + '/last_args.json', 'w') as f:
    json.dump(vars(args), f, indent = 4)

width = args.width

if(args.correct):
    width = args.width * 1.002

dx = width/(args.steps)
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

#space grid
y, x = np.meshgrid(np.linspace(0, width, args.steps) - width/2, np.linspace(0, width, args.steps)  - width/2)

PFC_obj = PFC_hex(args.steps,args.epsilon)
mod = (-4.0/5.0)*(args.base_state+(1.0/3.0)*np.sqrt(15*args.epsilon-36*(args.base_state**2)))

fig_g = plt.figure()
ax_g = fig_g.add_subplot()
ax_g.grid()

dts = args.dt_to_test
#dts = [0.01,0.025,0.05,0.1]#per poter fare il paragone con la prima, tutti i dt devono non solo essere un multiplo del primo, ma devono dare un intero per la variabile Nt_stop

if(args.mode.startswith("rand")):
    PFC_obj.init_random_crystal_seeds(args.base_state,mod,x,y,args.steps,width,args.n_seeds,args.mult,shape=args.shape,modulate=args.modulate, R=args.seed_radius, p=args.p)
elif(args.mode.startswith("center")):
    PFC_obj.init_crystal_seed_center(args.base_state,mod,x,y,args.steps,width,args.angle,args.mult,shape=args.shape,modulate=args.modulate, R=args.seed_radius, p=args.p)
elif(args.mode.startswith("GB")):
    PFC_obj.init_profile(args.base_state,mod,x,y,args.steps,[[width*(2.0/6.0),width/2],[width*(4.0/6.0),width/2]],[-args.angle,args.angle],args.mult,shape=args.shape,modulate=args.modulate, R=args.seed_radius, p=args.p)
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
    print_info = int(Nt_stop/100)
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
            if(check_norm):
                if(ind==0):
                    reference_evo.append(PFC_obj.psi)
                else:
                    compare = PFC_obj.psi - reference_evo[n]
                    Error.append(np.linalg.norm(compare,1))
            #print("\tcurrent time: {}, time of compared frame in the first evolution: {}".format(t,n*count*dt_ratio*dts[0]))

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
    energies.append(energy)
    maxima.append(maxs)
    minima.append(mins)
    labels.append(r'$\Delta t={}$'.format(dt))
    with open(args.save_dir + "/results.txt", "a") as f:
        print(r'$dt={}, |F[\psi(t_N)] - F[\psi(t_1)]| = {}$'.format(dt,abs(energy[-1]-energy[1])),file=f)

    print("Elapsed: {:.2f}s".format(time.time()-start))

make_plot(times,energies,r'$t$',r'$F[\psi]$',labels,1,args.save_dir,"total_energy")
make_plot(times,maxima,r'$t$',r'$max(\psi)$',labels,1,args.save_dir, "maxima")
make_plot(times,minima,r'$t$',r'$min(\psi)$',labels,1,args.save_dir, "minima")

if(check_norm):
    make_plot(times,Errors,r'$t$',r'$E(t,\Delta t)$',labels[1:],1,args.save_dir, "Errors",1)

    final_error = [err[-1] for err in Errors]
    print(final_error)
    print(dts[1:])
    make_plot(dts[1:],[final_error],r'$\Delta t$',r'$E(t,\Delta t)$',[r'$t={}$'.format(args.t_stop)],1,args.save_dir,"Error_vs_dt",1)
print("Elapsed: {:.2f}s".format(time.time()-start))
