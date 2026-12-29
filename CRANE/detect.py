import sys
import os
import numpy as np
import argparse
from test_tools.visual_tools import *
from scipy import ndimage
from scipy.ndimage import label, center_of_mass
from skimage.feature import peak_local_max
import matplotlib.pyplot as plt
from datetime import datetime

#This code implements a rudimentary atom detection mechanism for a PFC field.
'''
    Parameters:
    -field_array: np.ndarray,2D array containing the scalar field values

    Returns:
    -atom_positions: np.ndarray, Array of shape (n_atoms, 2) with (y, x) coordinates
    -labels: np.ndarray, Labeled array showing which pixels belong to which atom
    '''
def detect_atoms(field_array):
    #the PFC field in general takes value between -1 and 1, so we create a binary mask with 0 as threshold. Anything above 0 is part of
    #the atom and anything below is not
    #NOTE: depending on whether you are in the LEFT or RIGHT side of the phase diagram, you might need to reverse the role of zeros
    #and ones in the binary mask
    threshold = 0
    #print(threshold)
    binary = field_array>threshold

    # Label connected components
    labeled_array, num_features = label(binary)

    # Find center of mass for each component
    centers = center_of_mass(binary,labeled_array,range(1,num_features+1))
    atom_positions = np.array(centers)

    return atom_positions, labeled_array, binary

if __name__ == "__main__":
    now = datetime.now()  # Get current local date and time
    hour = now.hour       # Extract hour (0-23)
    minute = now.minute   # Extract minute (0-59)
    year = now.year
    month = now.month
    day = now.day
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_dir", type=str, help="STRING: name of the file with the data")
    parser.add_argument("--thr", type=int, help="int: threshold_percentile",default=98)
    parser.add_argument("--fr_start", type=int, help="INT: frame number", default=1)
    parser.add_argument("--fr_end", type=int, help="INT: frame end", default=1)
    parser.add_argument("--fr_skip", type=int, help="INT: frame skip", default=1)
    parser.add_argument("--dest_dir", type=str, help="STRING: destination directory",default = "same")
    parser.add_argument("--width", type=int, help="INT: domain size", default = 128)
    parser.add_argument("--grid_type", type=str, help="STR: \"centered\" or not", default = "")
    parser.add_argument("--num_evos", type=int, help="int: number of evolutions", default = 1)

    args = parser.parse_args()
    dest_dir = args.path_dir if args.dest_dir=="same" else args.dest_dir
    for ev in range(args.num_evos):
        evo_dir = dest_dir +f"/evo_{ev}"
        if(not(os.path.exists(evo_dir))):
            os.mkdir(evo_dir)
        #write last command used to history log
        with open(f'{evo_dir}/command_history.log', 'a') as f:
            f.write("{}/{}/{}, {}:{}\t".format(day, month, year, hour, minute) + ' '.join(sys.argv) + '\n')
        times = []
        N_atoms = []
        for fr in range(args.fr_start,args.fr_end,args.fr_skip):
            times.append(fr)
            data = args.path_dir + f"/evo_{ev}/frame_{fr}.npy"
            field_data = np.load(data)

            atom_pos_advanced, labels,binary = detect_atoms(field_data, threshold_percentile=args.thr)
            print(f"Evo #{ev}, frame #{fr}, Found {len(atom_pos_advanced)} atoms")
            N_atoms.append(len(atom_pos_advanced))

            filename = f"{evo_dir}/atom_positions_frame_{fr}"
            np.save('{}.npy'.format(filename), atom_pos_advanced)

            if(len(atom_pos_advanced)>0):
                sc_fig = plt.figure()
                sc_ax = sc_fig.add_subplot()

                #SAVE RESULTS
                sc_ax.scatter(atom_pos_advanced[:,1], atom_pos_advanced[:,0], color='blue', s=1)
                if(args.grid_type=="centered"):
                    sc_ax.set_xlim(-args.width/2,args.width/2)
                    sc_ax.set_ylim(-args.width/2,args.width/2)
                else:
                    sc_ax.set_xlim(0,args.width)
                    sc_ax.set_ylim(0,args.width)
                plt.savefig("{}.png".format(filename))
                plt.close()

        N_fig = plt.figure()
        N_ax = N_fig.add_subplot()
        N_ax.grid()
        N_ax.set_xlabel("#fr")
        N_ax.set_ylabel(r'$N_{atoms}$')
        N_ax.plot(times,N_atoms)
        plt.savefig(f"{evo_dir}/atoms_over_time.png")
        plt.close()
