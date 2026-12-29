import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from PIL import Image
import sys
sys.path.insert(0,"..")
from utilities.PFC_classes import PFC_hex
import matplotlib.animation as animation
import argparse
import sys
import os
import time
import json
from test_tools.visual_tools import *

start = time.time()

#This code produces a dataset of PFC evolutions. This is the first version, using the class "PFC_hex" of the PFC_classes library
parser = argparse.ArgumentParser()
parser.add_argument("--epsilon", type=float,help="FLOAT: phenomenological temperature")
parser.add_argument("--beta", type=float,help="FLOAT: mobility")#Note that beta is the name given to the coefficient multiplying the chemical potential in the allen-cahn formulation, while in the cahn-hilliard one it is the mobility, but the role is the same
parser.add_argument("--width", type=int, help="INT: width of the simulation cell")
parser.add_argument("--steps", type=int, help="INT: number of points used for each axis. ")
parser.add_argument("--correct", type= int, help="INT: apply (1) or not (0) the 1.002 correction to the simulation cell")
parser.add_argument("--timestep", type=float, help="FLOAT: integration step")
parser.add_argument("--mult", type=float, help="FLOAT: level of modulation of the initial seeds. 0 means no modulation, ∞ means extreme modulation (field goes to zero immediately)")
parser.add_argument("--base_state", type=float, help="FLOAT: uniform backgorund state")
parser.add_argument("--n_steps", type=int, help="INT: number of integration steps")
parser.add_argument("--n_frames", type=int, help="INT: number of steps between each save")
parser.add_argument("--wait_steps", type=int, help="INT: number of steps to perform befor starting to save")
parser.add_argument("--save_dir", type=str, help="STRING: directory to save data")
parser.add_argument("--n_evos", type=int, help="INT: number of evolutions")
args = parser.parse_args()

print_info = int(args.n_steps/10)
a0 = 7
#number of points and domain size (square grid)
width = args.width

if(args.correct):
    width = 1.002*width

steps= args.steps
size = steps**2#number of lattice points

dx = width/(steps)
dt=args.timestep
dy=dx #the same spacing is used in both directions
#space grid
y, x = np.meshgrid(np.linspace(0, width, steps), np.linspace(0, width, steps)) 

#frequencies
q = 2*np.pi*np.fft.fftfreq(steps,dx)
q2 = np.zeros((steps,steps))
for i in range(steps):
    for j in range(steps):
        q2[i,j] = q[i]**2 + q[j]**2

if(not(os.path.isdir(args.save_dir))):
    print("creating and writing in " + args.save_dir)
    os.mkdir(args.save_dir)
else:
    print("writing in " + args.save_dir)

#write command arguments as a JSON dictionary
with open(args.save_dir + '/last_args.json', 'w') as f:
    json.dump(vars(args), f, indent = 4)

#write last command used to history log
with open(args.save_dir + '/command_history.log', 'a') as f:
    f.write(' '.join(sys.argv) + '\n')

print("Parameters in use:\n\t epsilon: {}, \n\t mobility: {}, \n\t width: {}, \n\t correcting width? : {}, \n\t number of points: {}, \n\t timestep: {}, \n\t psi_0: {}, \n\t number of steps: {}, \n\t number of steps between each frame: {}, \n\t save directory: {}, \n\t number of evolutions: {}, \n\t dx: {}, \n\t dy: {}".format(args.epsilon,args.beta,args.width,args.correct,args.steps,dt,args.base_state,args.n_steps,args.n_frames,args.save_dir,args.n_evos,dx,dy))

PFC_obj = PFC_hex(steps,args.epsilon)

#DATASET PRODUCTION LOOP
for evo in range(0,args.n_evos):
    n_seeds = np.random.randint(1,5)#use a different number of seeds for each evolution
    mod = (4.0/5.0)*(-args.base_state+(1.0/3.0)*np.sqrt(15*args.epsilon-36*(args.base_state**2)))
    angles, positions = PFC_obj.init_random_crystal_seeds(args.base_state,mod,x,y,steps,width,n_seeds,args.mult)
    
    print("\tEVOLUTION #{}/{}, number of seeds: {}".format(evo+1,args.n_evos,n_seeds))
    dir_evo = args.save_dir + "/evo_{}".format(evo)#Directory used to store the single evolution
    
    #If does not exist, it is created, otherwise the old content is deleted before beginning the simulation 
    if(not(os.path.isdir(dir_evo))):
        print("\tcreating and writing in " + dir_evo)
        os.mkdir(dir_evo)
    else:
        for item in os.listdir(dir_evo):
            item_path = os.path.join(dir_evo,item)
            try:
                if(os.path.isfile(item_path)):
                    os.remove(item_path)
            except Exception as e:
                print("failed to delete {}, {}".format(item_path,e))
        print("\twriting in " + dir_evo)

    #Save data about angle and seed positions, might be useful for amplitude computations
    np.save(dir_evo + "/angle_data.npy",angles)
    np.save(dir_evo + "/position_data.npy",np.array(positions))

    count = 0
    energy = []
    times = []
    avg = []
    t = 0
    n = 0
    
    #some idle integration steps might be performed (for most uses, wait_steps can be set to zero)
    while (count<=args.wait_steps):
        PFC_obj.update(dt,args.beta,q2)
        count+=1
        t+=dt

    #SINGLE EVOLUTION PRODUCTION LOOP
    while(count<=args.n_steps):
        if((count)%(args.n_frames)==0):
            energy.append(np.mean(PFC_obj.energy_density(q2)))
            avg.append(np.mean(PFC_obj.psi))
            np.save(dir_evo + "/frame_{}.npy".format(n),PFC_obj.psi)
            times.append(t)
            n+=1
        if((count)%(print_info)==0):
            print("\tstep #{}/{}, average: {:.5f}, energy: {:.5f}, min: {:.5f}, max: {:.5f}, Elapsed: {:.2f}s".format(count,args.n_steps, avg[-1], energy[-1], np.min(PFC_obj.psi), np.max(PFC_obj.psi),time.time()-start))

        PFC_obj.update(dt,args.beta,q2)
        count+=1
        t+=dt

    #plotting
    make_plot(times,[energy],"t","F",[r'$F[\psi(t)]$'],1,dir_evo,"energy",1)
    make_plot(times,[avg],"t",r'$<\psi>$',[r'$<\psi>(t)$'],1,dir_evo,"average",1)
    print("Elapsed: {:.2f}s".format(time.time()-start))
