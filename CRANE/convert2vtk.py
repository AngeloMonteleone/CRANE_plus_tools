import argparse
import os
from src.utils import seq2vtk,save_vtk
import matplotlib.pyplot as plt
import numpy as np
import torch
import sys
import scipy
sys.path.insert(0,"..")
from utilities.PFC_classes import PFC_hex_v2, PFC_common
from test_tools.visual_tools import *
from numba import njit
import time

parser = argparse.ArgumentParser()
parser.add_argument("--first_path", default="a",nargs='+', type=str, help="STRING: path of evolution to convert")
parser.add_argument("--save_path", default="a", type=str, help="STRING: path where to save (if not provided the same path as the original data is used)")
parser.add_argument("--mode", default="vtk", type=str, help="STRING:convert to vtk files (vtk) or conmvert to amplitudes (amp)")
parser.add_argument("--limits",type=float, nargs='+', default = [-1,1])
parser.add_argument("--frame_start",type=int)
parser.add_argument("--frame_end",type=int)
parser.add_argument("--width",type=int,default = 128)
parser.add_argument("--steps",type=int,default = 128)
parser.add_argument("--scalings",type=int, nargs='+', default = 8)
parser.add_argument("--kernel_size",type=int,default = 3)
parser.add_argument("--k",type=float, default = 0.46)
parser.add_argument("--lamb",type=float, default = 0.6)
parser.add_argument("--delta",type=float, default = 1)
parser.add_argument("--angle",type=float, default = 0)
parser.add_argument("--save_amp",type=int,default = 0)
parser.add_argument("--save_amp_coarse",type=int,default = 1)
parser.add_argument("--skip_frames",type=int,default = 1)
parser.add_argument("--cut", type=float, default = 1)
args = parser.parse_args()

#onlyfiles = [f for f in os.listdir(args.first_path) if os.path.isfile(os.path.join(args.first_path, f))]
#for frame in onlyfiles:
total_size = 0
limit_size = 1024**3
first_frame = args.frame_start
# png_freq = int((args.frame_end-args.frame_start)/10)
png_freq = 1
start = time.time()
if(args.mode.startswith("fft-nolog")):
    fft_limits_log = [0,1]
else:
    fft_limits_log = [-17,0]

def cut(arr,steps):
    lower_left_corner = arr[int(steps/2)-1:steps-1,int(steps/2)-1:steps-1]
    return lower_left_corner

def get_coarse(amplitudes,x_arr,y_arr,x_grid_coarse,y_grid_coarse):
    ret = []
    for j in range(len(amplitudes)):
        interp_func = scipy.interpolate.RegularGridInterpolator((x_arr,y_arr),amplitudes[j],method='linear',bounds_error = 'false',fill_value=np.nan)#controlla la fill value: nan potrebbe fare casini
        ret.append(interp_func((x_grid_coarse,y_grid_coarse)))
    return ret

def check_convert(seq,first_frame,save_direc,delta):
    tensor = torch.tensor(seq).unsqueeze(0)
    seq2vtk(tensor,save_direc,start_snap = first_frame,delta=delta)

def fft_njit(data):
    data_hat = np.fft.fft2(data)
    data_hat_centered = np.fft.fftshift(data_hat)
    test = np.abs(data_hat_centered)
    data_norm_no_log = test/np.max(test)
    return np.log10(data_norm_no_log)

def fft_njit_squared(data,logmode = 0):
    data_hat = np.fft.fft2(data)
    data_hat_centered = np.fft.fftshift(data_hat)
    test = np.abs(data_hat_centered)**2
    data_norm_no_log = test/np.max(test)
    return np.log10(data_norm_no_log) if logmode else data_norm_no_log
    # return np.log10(data_norm_no_log)
'''
if(args.save_path=="a"):
    direc = args.first_path
else:
    direc = args.save_path
'''
x_arr = np.linspace(0, args.width, args.steps) - args.width/2
y_arr = np.linspace(0, args.width, args.steps) - args.width/2
y, x = np.meshgrid(x_arr, y_arr)
for direc in args.first_path:
    if(args.mode.startswith("vtk")):
        seqToConvert =[]
        if(not(os.path.exists(direc + "/vtk"))):
            os.mkdir(direc + "/vtk")
    elif(args.mode.startswith("fft")):
        # times = []
        # C = []
        if(args.mode.startswith("fft-nolog")):
            fftdirec = direc + "/FFT___"
        else:
            fftdirec = direc + "/FFT"
        fftdirec_surf = fftdirec + "/surf"
        for _ in [fftdirec,fftdirec_surf]:
            if(not(os.path.exists(_))):
                os.mkdir(_)
        dx = args.width/args.steps
        '''
        q = 2*np.pi*np.fft.fftfreq(args.steps,dx)[int(args.steps/2):]
        qx = np.zeros((int(args.steps/2),int(args.steps/2)))
        qy = np.zeros((int(args.steps/2),int(args.steps/2)))
        q2 = np.zeros((int(args.steps/2),int(args.steps/2)))
        
        for i in range(int(args.steps/2)):
            for j in range(int(args.steps/2)):
                qx[i,j] = q[i]
                qy[i,j] = q[j]
                q2[i,j] = q[i]**2 + q[j]**2
    '''
        q = 2*np.pi*np.fft.fftfreq(args.steps,dx)
        q=np.fft.fftshift(q)
        qx = np.zeros((args.steps,args.steps))
        qy = np.zeros((args.steps,args.steps))
        q2 = np.zeros((args.steps,args.steps))

        for i in range(int(args.steps)):
            for j in range(int(args.steps)):
                qx[i,j] = q[i]
                qy[i,j] = q[j]
                q2[i,j] = q[i]**2 + q[j]**2
        if(args.mode.startswith("fftcut")):
            PFC_cut = PFC_common(args.steps)
            fourier_dir = direc + f"/FFT/cut{args.cut}_FOURIER"
            field_dir = direc + f"/FFT/cut{args.cut}_FIELD"
            for _ in [fourier_dir,field_dir]:
                if(not(os.path.exists(_))):
                    os.mkdir(_)
    elif(args.mode.startswith("amp")):
        PFC_obj = PFC_hex_v2(args.steps,args.lamb,args.k,args.delta)
        x_grids_coarse = []
        y_grids_coarse = []
        for scaling in args.scalings:
            x_coarse = np.linspace(0, args.width, int(args.steps/scaling)) - args.width/2
            y_coarse = np.linspace(0, args.width, int(args.steps/scaling)) - args.width/2
            #print((x_coarse,y_coarse))
            y__coarse, x__coarse = np.meshgrid(x_coarse,y_coarse)#PROVA A CAMBIARE QUI!
            y_grids_coarse.append(y__coarse)
            x_grids_coarse.append(x__coarse)
        unit_cell_length = int(4*np.pi/np.sqrt(3))
        a0=unit_cell_length

    if("-png" in args.mode and not(os.path.exists(direc + "/snaps"))):
        os.mkdir(direc + "/snaps")

    for i in range(args.frame_start,args.frame_end+1,5):

        frame_path = direc + "/frame_{}.npy".format(i)
        if(os.path.exists(frame_path)):
            frame_size = os.path.getsize(frame_path)
            total_size += frame_size
            data_to_load = np.load(frame_path)
        else:
            continue
        
        if(args.frame_start == args.frame_end):
            save_png2D(x,y,data_to_load,direc + "/snaps",i)
        else:
            if("-png" in args.mode and (i%png_freq == 0)):
                save_png2D(x,y,data_to_load,direc + "/snaps",i,args.limits,savenpy = (0 if png_freq==1 else 1))
            if(i%20 == 0):
                print("file: {}, size: {:.2f}MB, total running size: {:.2f}MB, elapsed: {:.2f}".format(frame_path,frame_size/(1024**2),total_size/(1024**2),time.time()-start))

        if(total_size>limit_size and args.mode.startswith("vtk")):
            print("exceeded limit size of {:.2f}MB --> starting conversion from frame #{}".format(limit_size/(1024**2),first_frame))
            check_convert(seqToConvert,first_frame,direc,delta = args.skip_frames)
            total_size = 0
            seqToConvert = []
            first_frame = i+1

        if(args.mode.startswith("vtk")):
            if(os.path.exists(frame_path)):
                seqToConvert.append([data_to_load.tolist()])
        elif(args.mode.startswith("fft")):
            # save_png2D(x,y,fft_njit(data_to_load),direc + "/FFT",i, [-15,0],colmap="viridis")
            if(args.mode.startswith("fft-nolog")):
                P = fft_njit_squared(data_to_load,logmode = 0)
            else:
                P = fft_njit_squared(data_to_load,logmode = 1)
            # M = np.max(P)
            # C.append(P[args.steps-1,args.steps-1]/M)
            # times.append(i)

            if(i%png_freq == 0):
                save_png2D(qx,qy,P,fftdirec,i, fft_limits_log,suffix="_sq",colmap="viridis")
                # save_png2D_surface(qx,qy,P,fftdirec_surf,i, fft_limits_log,suffix="_sq_surf",colmap="viridis")
                if(args.mode.startswith("fftcut")):
                    PFC_cut.set_profile(data_to_load)
                    fourier_data = PFC_cut.psi_cutoff_analysis(args.cut,q2)
                    field_data = np.real(fourier_data)
                    # save_png2D(x,y,fft_njit(fourier_data),fourier_dir,i, [-15,0],colmap="viridis")
                    P_cut = fft_njit_squared(fourier_data)
                    save_png2D(qx,qy,P_cut,fourier_dir,i,fft_limits_log, suffix="_sq",colmap="viridis")
                    save_png2D(x,y,field_data,field_dir,i,args.limits)
        elif(args.mode.startswith("amp")):
            PFC_obj.set_profile(data_to_load)
            amplitudes = PFC_obj.get_amplitudes(x,y,args.steps,args.angle,sig = unit_cell_length)

            for j in range(len(amplitudes)):
                if(args.save_amp):
                    if(not(os.path.exists(direc + "/amp_{}".format(j+1)))):
                        os.mkdir(direc + "/amp_{}".format(j+1))

                    np.save(direc + "/amp_{}/frame_{}.npy".format(j+1,i),amplitudes[j])

            if(args.save_amp_coarse):
                for k in range(len(args.scalings)):
                    scaling = args.scalings[k]
                    x_grid_coarse = x_grids_coarse[k]
                    y_grid_coarse = y_grids_coarse[k]
                    amplitudes_coarse = get_coarse(amplitudes,x_arr,y_arr,x_grid_coarse,y_grid_coarse)
                    totcoarse = np.zeros((int(args.steps/scaling),int(args.steps/scaling)))#ultima modifica di ieri

                    if(not(os.path.exists(direc + "/amp_coarse_abs_sc{}".format(scaling)))):
                        os.mkdir(direc + "/amp_coarse_abs_sc{}".format(scaling))

                    for j in range(len(amplitudes)):
                        totcoarse += abs(amplitudes_coarse[j])**2#non solo re
                        if(not(os.path.exists(direc + "/amp_coarse{}_sc{}".format(j+1,scaling)))):
                            os.mkdir(direc + "/amp_coarse{}_sc{}".format(j+1,scaling))

                        np.save(direc + "/amp_coarse{}_sc{}/frame_{}.npy".format(j+1,scaling,i),amplitudes_coarse[j])

                    np.save(direc + "/amp_coarse_abs_sc{}/frame_{}.npy".format(scaling,i),totcoarse)

    if(args.mode.startswith("vtk")):
        check_convert(seqToConvert,first_frame,direc + "/vtk",delta = args.skip_frames)
    # elif(args.mode.startswith("fft")):
    #     make_plot(times, C, "#fr", r'$C(t)$', "", 1, direc + "/FFT", "C")
