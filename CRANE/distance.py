import os
import numpy as np
import matplotlib.pyplot as plt
import argparse
import time
from test_tools.visual_tools import *

#This code is to be used on the output of "detect.py", which should be applied on the dataset and on the test results of a NN.
#This code computes the distance between each atom of the true data and atoms of the predicted data, to see if there is at least
#one atom matching in a similar position. If not, the predicted data has a missing atom. 

start = time.time()
parser = argparse.ArgumentParser()
parser.add_argument("--direc_1", type=str, help="STRING: name of the direc with the true data")
parser.add_argument("--direc_2", type=str, help="STRING: name of the direc with the pred data")
parser.add_argument("--fr_start", type=int, help="INT: frame number", default=1)
parser.add_argument("--fr_end", type=int, help="INT: frame end", default=1)
parser.add_argument("--fr_skip", type=int, help="INT: frame skip", default=1)
parser.add_argument("--dest_dir", type=str, help="STRING: destination directory",default = "same")
parser.add_argument("--print_info", type=int, help="INT: print infomration", default = 0)
parser.add_argument("--width", type=int, help="INT: domain size", default = 128)
parser.add_argument("--grid_type", type=str, help="STR: \"centered\" or not", default = "")
parser.add_argument("--num_evos", type=int, help="int: number of evolutions", default = 1)

args = parser.parse_args()

dest_dir = args.direc_2 if args.dest_dir=="same" else args.dest_dir
found_over_time_avg =[]
not_found_over_time_avg =[]
for ev in range(args.num_evos):
    evo_dir = dest_dir +f"/evo_{ev}"
    if(not(os.path.exists(evo_dir))):
        os.mkdir(evo_dir)

    times = []
    found_over_time = []
    not_found_over_time = []

    for fr in range(args.fr_start,args.fr_end,args.fr_skip):
        true_data = np.load(f"{args.direc_1}/evo_{ev}/atom_positions_frame_{fr}.npy")
        pred_data = np.load(f"{args.direc_2}/evo_{ev}/atom_positions_frame_{fr}.npy")
        dist = []

        if(len(true_data)==0):
            print("no true atoms--> skipping")
            continue

        times.append(fr)

        if(len(pred_data)==0):
            print("yes true atoms, but no pred atoms --> setting found = 0, not_found =1")
            found_over_time.append(0)
            not_found_over_time.append(1)
            continue

        #COMPUTE DISTANCES
        for i in range(len(true_data)):
            dist.append([])
            for j in range(len(pred_data)):
                dist[i].append(np.sqrt((true_data[i][0]-pred_data[j][0])**2 + (true_data[i][1]-pred_data[j][1])**2))

        sc_fig = plt.figure()
        sc_ax = sc_fig.add_subplot()
        #SAVE RESULTS
        sc_ax.scatter(true_data[:,0], true_data[:,1], color='blue', s=1)

        count = 0
        not_found = 0
        for i in range(len(dist)):
            dist_sort = sorted(dist[i])
            check = 0
            #IF THERE ARE MORE THAN 10 COMPUTED DISTANCE, EVALUATE JUST THE FIRST 10 (THE AIM IS TO SEE IF ATOMS MATCH)
            lim = len(dist_sort) if len(dist_sort)< 10 else 10
            for j in range(lim):
                if(dist_sort[j]<1):
                    if(check==0):
                        count+=1
                    check+=1
                if(check>1):
                    if(args.print_info):
                        print("anomalous case at index {}, list {}".format(i,dist_sort[0:10]))

            if(check==0):
                not_found +=1
                if(args.print_info):
                    print("{}-th atom not found. Original position: {}".format(i,true_data[i]))
                sc_ax.scatter(true_data[i][0], true_data[i][1], color='red', s=3)

        found_over_time.append(count/len(dist))
        not_found_over_time.append(not_found/len(dist))
        filename = f"{evo_dir}/atom_positions_missed_frame_{fr}.png"

        print(f"saving in {filename}")
        print("\ttot well positioned: {}/{}={:.2f}".format(count,len(dist),count/len(dist)))
        print("\ttot not well positioned: {}/{}={:.2f}".format(not_found,len(dist),not_found/len(dist)))

        if(args.grid_type=="centered"):
            sc_ax.set_xlim(-args.width/2,args.width/2)
            sc_ax.set_ylim(-args.width/2,args.width/2)
        else:
            sc_ax.set_xlim(0,args.width)
            sc_ax.set_ylim(0,args.width)
        plt.savefig(filename)
        plt.close()
        print(f"\tElapsed {time.time()-start:.2f} s")

    plt.close()
    #PLOTTING TOOLS
    make_plot(times, [found_over_time, not_found_over_time], "t", "", ["found", "not found"], 1, evo_dir, "found_over_time")
    found_over_time_avg.append(found_over_time)
    not_found_over_time_avg.append(not_found_over_time)
    # sc_fig = plt.figure()
    # sc_ax = sc_fig.add_subplot()
    # sc_ax.plot(times,found_over_time,label="found")
    # sc_ax.plot(times,not_found_over_time,label="not found")
    # sc_ax.set_xlabel("t")
    # sc_ax.set_ylabel("")
    # sc_ax.legend()
    # sc_ax.grid()
    # plt.savefig(f"{evo_dir}/found_over_time.png")
    print(f"\nElapsed {time.time()-start:.2f} s")
    plt.close()

colors  = ["blue", "orange"]
std_colors = ["lightblue", "bisque"]
#PLOTTING TOOLS
make_plot_std(times, [np.mean(found_over_time_avg, axis = 0),np.mean(not_found_over_time_avg, axis = 0)], [np.std(found_over_time_avg, axis = 0),np.std(not_found_over_time_avg, axis = 0)], "t",r"", [ "found", "not found"], 1, dest_dir, "found_over_time_avg", colors, std_colors)
print(f"\nElapsed {time.time()-start:.2f} s")
