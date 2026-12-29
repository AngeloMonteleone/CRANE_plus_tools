from test_tools.visual_tools import *
import numpy as np
import matplotlib.pyplot as plt

#This function computes the angular average of a power spectrum
def angular_average(array_2d,qx,qy, center=None, debug=0):
    if center is None:
        qy0, qx0 = 0.0, 0.0
    else:
        qy0, qx0 = center

    qx_mesh, qy_mesh = np.meshgrid(qx, qy)

    #Convert to polar coordinates in frequency space
    q = np.sqrt((qx_mesh-qx0)**2+(qy_mesh-qy0)**2)

    #Create radial bins
    #Adjust the binning: use actual frequency spacing
    q_max = np.max(q)
    dq=np.mean(np.abs(np.diff(qx)))#Assume uniform spacing
    n_bins = int(np.ceil(q_max/dq))
    q_bins = np.linspace(0, q_max, n_bins)

    #Digitize to assign each point to a frequency bin
    q_indices = np.digitize(q.ravel(), q_bins)

    #Compute mean for each radial frequency
    g_q_mean = np.array([array_2d.ravel()[q_indices == i].mean() for i in range(len(q_bins))])
    g_q=g_q_mean

    #Remove NaN entries (from empty bins)
    valid = ~np.isnan(g_q)
    q_plot = q_bins[valid]
    g_q_plot = g_q[valid]

    if(debug):
        print("\n\n")
        print(q_max)
        print(dq)
        print(n_bins)
        print(q_bins)
        print(q_indices)
        print([array_2d.ravel()[q_indices == i].mean() for i in range(len(q_bins))])
        print("\n\n")
    return q_plot, g_q_plot

#Plots the angular average alung with a color plot of the power spectrum
def plot_colorplot(path,q,index,L,ylab,ext=[-40,0],logmode = 0):
    filename = f"frame_{index}_sq.npy"
    filename_avg = f"frame_{index}_sq_avg.png"
    array_2d = np.load(path+filename)

    #Set up frequencies
    qx = np.zeros((L,L))
    qy = np.zeros((L,L))
    for i in range(int(L)):
        for j in range(int(L)):
            qx[i,j] = q[i]
            qy[i,j] = q[j]

    q, g_q = angular_average(array_2d,q,q)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    array_2d_to_plot = np.log10(array_2d) if logmode else array_2d
    graph = axes[0].pcolormesh(qx,qy,array_2d_to_plot,cmap = 'viridis',vmin=ext[0],vmax=ext[1])
    fig.colorbar(graph)
    axes[0].set_xlabel(r'$q_x$')
    axes[0].set_ylabel(r'$q_y$')

    #Angular average
    g_q_to_plot = np.log10(g_q) if logmode else g_q
    axes[1].plot(q, g_q_to_plot,'b-',linewidth=2)

    axes[1].set_xlabel(r'$q$')
    ylab = r'$\log_{10}(\langle$' + ylab + r'$\rangle)$' if logmode else r'$\langle$' + ylab + r'$\rangle$'
    axes[1].set_ylabel(ylab)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path+filename_avg)
    plt.close()

#plots the true and predicted angular average (in relation to a NN test result and a testset true data)
def plot_compare(paths,labels,fftq,ylab,index,norm=0, logmode = 0):
    if(len(paths)!=len(labels) or (norm==1 and len(paths)!=2)):
        raise NotImplementedError("something something not implemented")
    filename = f"frame_{index}_sq.npy"
    filename_avg = f"frame_{index}_sq_avg_comp.png"

    #setup plot
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.set_xlabel(r'$q$')
    ylab = r'$\log_{10}(\langle$' + ylab + r'$\rangle)$' if logmode else r'$\langle$' + ylab + r'$\rangle$'
    ax.set_ylabel(ylab)
    ax.grid(True, alpha=0.3)
    if(norm==1):
        profiles = []

    for i in range(len(paths)):
        print(i)
        path = paths[i]
        array_2d = np.load(path+filename)

        #computes average
        q, g_q = angular_average(array_2d,fftq,fftq)
        g_q_to_plot = np.log10(g_q) if logmode else g_q
        if(norm==1):
            profiles.append(g_q_to_plot)

        ax.plot(q, g_q_to_plot, linewidth=2,label=labels[i])

    ax.legend()
    plt.savefig(paths[-1]+filename_avg)
    plt.close()

    #"partial norms" can be computed to test the similarity between the true and predicted average
    if(norm==1):
        mask_upper = np.where(q>1.2,1,0)
        mask_middle = np.where(q>=0.8,1,0) & np.where(q<=1.2,1,0)
        mask_lower = np.where(q<0.8,1,0)
        diff = profiles[1]-profiles[0]

        full_norm = np.linalg.norm(diff,ord=2)
        middle_norm = np.linalg.norm(diff*mask_middle,ord=2)
        lower_norm = np.linalg.norm(diff*mask_lower,ord=2)
        upper_norm = np.linalg.norm(diff*mask_upper,ord=2)
        
        return full_norm, lower_norm, middle_norm, upper_norm
