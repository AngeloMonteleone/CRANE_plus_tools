import numpy as np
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

#This code produces a dataset of PFC evolutions. This is the second version, using the class "PFC_hex_v2" of the PFC_classes library

#references
#[1]  M. Punke and M. Salvalaglio. “Hybrid-PFC: Coupling the phase-field crystal model and its amplitude-equation formulation”.
#In: Computer Methods in Applied Mechanics and Engineering 436 (2025), p. 117719. issn: 0045-7825. doi: https://doi.org/10.1016/j.cma.2024.117719

#Date information
now = datetime.now()
hour = now.hour
minute = now.minute
year = now.year
month = now.month
day = now.day

start = time.time()

parser = argparse.ArgumentParser()
#PFC parameters. Use default parameters from [1]
parser.add_argument("--lambd", type=float, default = 0.6)
parser.add_argument("--kappa", type=float, default = 0.46)
parser.add_argument("--delta", type=float, default = 1)
parser.add_argument("--beta", type=float, default = 0.66)#Note that beta is the name given to the coefficient multiplying the chemical potential in the allen-cahn formulation, while in the cahn-hilliard one it is the
parser.add_argument("--correct", type=int, default = 0)
parser.add_argument("--mult", type=float, default = 4*np.pi/np.sqrt(3))
parser.add_argument("--base_state", type=float, default = 0.849)
parser.add_argument("--shape", type=str, default="L_p")
parser.add_argument("--p", type=float, default=2)
parser.add_argument("--R", type=int, default=1)

#simulation parameters
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--steps",type=int, default=128)
parser.add_argument("--timestep", type=float)
parser.add_argument("--t_stop", type=int)
parser.add_argument("--number_of_frames", type=int)
parser.add_argument("--number_of_evos", type=int)
parser.add_argument("--save_dir", type=str)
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
with open(args.save_dir + "/results.txt", "w") as f:
    pass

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

dt = args.timestep

#PARAMETERS USEFUL FOR THE DEFINITION OF THE INITIAL STATE, TAKEN FROM: 
#https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
y, x = np.meshgrid(np.linspace(0, width, args.steps) - width/2, np.linspace(0, width, args.steps) - width/2)#NB:con l'inizializzazione di Maik e' importante centrare la griglia nell'origine
c1 = 1
c2 = 1
c3 = 16
c4 = -20

energies = []
maxima = []
minima = []
labels = []

radicando = 0.25-(1.25*(args.lambd-args.kappa)-1.0/16.0)
print("radicando: {}".format(radicando))
if(args.base_state > 0.5 + np.sqrt(radicando)):
    print("Option 1.1")
    BPlus = (2*args.delta-4*args.base_state)*c1/5
    BMinus = (2*args.delta-4*args.base_state)*c1/5
elif(args.base_state < 0.5 - np.sqrt(radicando)):
    print("Option 1.2")
    BPlus = (2*args.delta-4*args.base_state)*c1/5
    BMinus = (2*args.delta-4*args.base_state)*c1/5
else:
    print("Option 2")
    BPlus = ((2*args.delta-4*args.base_state)*c1+2*np.sqrt((args.delta**2)*c2+c3*args.delta*args.base_state+c4*(args.lambd-args.kappa)-c3*(args.base_state**2)))
    BMinus = ((2*args.delta-4*args.base_state)*c1-2*np.sqrt((args.delta**2)*c2+c3*args.delta*args.base_state+c4*(args.lambd-args.kappa)-c3*(args.base_state**2)))

if(args.base_state>args.delta/2):
    print("B-")
    B = BMinus
else:
    print("B+")
    B = BPlus

mod = B/2 #Here I divide by two and not by four as I initialize the field using cosines instead of exponentials
print("amplitude: {}".format(mod))

#DATASET PRODUCTION LOOP
for evo in range(args.number_of_evos):
    print("using lambda = {}, kappa = {}, delta = {}".format(args.lambd,args.kappa,args.delta))
    PFC_obj = PFC_hex_v2(args.steps,args.lambd,args.kappa,args.delta)
    dir_evo = args.save_dir + "/evo_{}".format(evo)#Directory used to store the single evolution
    #If does not exist, it is created, otherwise the old content is deleted before beginning the simulation
    if(not(os.path.isdir(dir_evo))):
        print("\tcreating and writing in " + dir_evo)
        os.mkdir(dir_evo)

    n_seeds = np.random.randint(1,5)
    print("initializing {} seeds at random positions, using shape \'{}\'".format(n_seeds,args.shape))
    angles, pos = PFC_obj.init_random_crystal_seeds(args.base_state,mod,x,y,args.steps,width,n_seeds,args.mult,shape = args.shape, modulate = True, R=args.R,p=args.p)
    np.save(dir_evo + "/pos.npy", pos)
    np.save(dir_evo + "/angles.npy", angles)

    with open(dir_evo + "/seed_data.txt", "w") as f:
        pass
    with open(dir_evo + "/seed_data.txt", "a") as f:
        for i in range(len(pos)):
            print("pos: {}, angle: {}".format(pos[i],angles[i]),file=f)

    count = 0
    energy = []
    mins = []
    maxs = []
    avg = []
    times = []
    t = 0
    n = 0
    Nt_stop = int(args.t_stop/dt)
    n_frames = int(Nt_stop/args.number_of_frames)
    print_info = int(Nt_stop/100)

    #SINGLE EVOLUTION PRODUCTION LOOP
    while(count<=Nt_stop):
        energy.append(np.mean(PFC_obj.energy_density(q2)))
        avg.append(np.mean(PFC_obj.psi))
        mins.append(np.min(PFC_obj.psi))
        maxs.append(np.max(PFC_obj.psi))
        times.append(t)

        if(count%n_frames==0):
            print("\tSaving frame #{}, at t={}".format(n,t))
            np.save(dir_evo + "/frame_{}.npy".format(n),PFC_obj.psi)
            n+=1
        if((count)%(print_info)==0):
            print("\tstep #{}/{}, average: {:.5f}, energy: {:.5f}, min: {:.5f}, max: {:.5f}, Elapsed: {:.2f}s".format(count, Nt_stop, avg[-1], energy[-1], np.min(PFC_obj.psi), np.max(PFC_obj.psi),time.time()-start))

        PFC_obj.update(dt,args.beta,q2)
        count+=1
        t+=dt

    #PLOTTING
    make_plot(times,[energy],r'$t$',r'$F[\psi]$',[""],1,dir_evo,"total_energy")
    make_plot(times,[maxs],r'$t$',r'$max(\psi)$',[""],1,dir_evo, "maxima")
    make_plot(times,[mins],r'$t$',r'$min(\psi)$',[""],1,dir_evo, "minima")
    print("Elapsed: {:.2f}s".format(time.time()-start))

print("Elapsed: {:.2f}s".format(time.time()-start))
