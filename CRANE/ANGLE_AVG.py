from test_tools.visual_tools import *
import numpy as np
import sys
sys.path.insert(0,"..")
from utilities.angular import *

#This code computes the angular average of the power spectrum data related to a given dataset of PFC evolution. The power spectrum
#of the PFC field needs to be computed beforehand.

if __name__ == "__main__":
    #PARAMETERS: NUMBER OF EVOLUTIONS, NUMBER OF FRAMES AND WHETHER THE POWER SPECTRUM IS IN LOG SCALE OR NOT
    num_evos = 1
    num_frames = 161
    data_is_in_log = 0
    logmode = not(data_is_in_log)

    if(data_is_in_log):
        fft_limits = [-17,0]
    else:
        fft_limits = [0,1]

    avg_low = np.zeros(num_frames)
    avg_mid = np.zeros(num_frames)
    avg_upp = np.zeros(num_frames)
    
    #PARAMETERS: LOCATION OF OUTPUT DATA
    path = f"CRANE/test_results/standart_tests/HPC128_bigger/"
    for i in range(num_evos):
        L = 128
        dx = 1
        q = 2*np.pi*np.fft.fftfreq(L,dx)
        q=np.fft.fftshift(q)

        #NOTE: during the Thesis I had a convention for which "FFT" was the directory containing power spectrum data in log scale
        #and "FFT___" was the directory with the power spectrum data without the logscale
        if(data_is_in_log):
            #PARAMETERS: LOCATION OF TEST DATA
            path_orig = f"CRANE/data/testset128/evo_{i}/FFT/"
            path_pred = path + f"evo_{i}/FFT/"
        else:
            #PARAMETERS: LOCATION OF TEST DATA
            path_orig = f"CRANE/data/testset128/evo_{i}/FFT___/"
            path_pred = path + f"evo_{i}/FFT___/"

        #computation of partial norms
        full,low,mid,upp = [],[],[],[]
        t = []
        print(path_orig)
        for index in range(0,num_frames):
            t.append(index)
            ylab = r'$\log_{10}(P)$' if data_is_in_log else r'$P$'
            
            #PLOTTING TOOLS
            l2_full, l2_low, l2_mid, l2_upp=plot_compare([path_orig,path_pred],["true","predicted"],q,ylab,index,norm=1,logmode = logmode)

            full.append(l2_full)
            low.append(l2_low)
            mid.append(l2_mid)
            upp.append(l2_upp)

        #PLOTTING TOOLS
        make_plot(t, [low,mid,upp], "#fr",r"$l_2$ norm", [ "lower norm", "middle norm", "upper norm"], 1, path_pred, "norm")
        make_plot(t, [np.log10(low),np.log10(mid),np.log10(upp)], "#fr",r"$l_2$ norm", [ "lower norm", "middle norm", "upper norm"], 1, path_pred, "norm_LOG")
        avg_low += np.array(low)
        avg_mid += np.array(mid)
        avg_upp += np.array(upp)

    avg_low/=num_evos
    avg_mid/=num_evos
    avg_upp/=num_evos
    
    #PLOTTING TOOLS
    make_plot(t, [avg_low,avg_mid,avg_upp], "#fr",r"$l_2$ norm", [ "lower norm", "middle norm", "upper norm"], 1, path, "norm")
    make_plot(t, [np.log10(avg_low),np.log10(avg_mid),np.log10(avg_upp)], "#fr",r"$l_2$ norm", [ "lower norm", "middle norm", "upper norm"], 1, path, "norm_LOG")
