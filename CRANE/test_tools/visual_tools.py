import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
'''
THIS LIBRARY IS FOR THE VISUALIZATION TOOLS USED IN THE TEST SCRIPTS:
-save_frame: save a 2d pcolormesh of a single frame
-save_frame_compare: compare the pcolormeshhhhh of the true and predicted data. In the output we have the true, the predicted data and the difference between them
-make_hist: produce a histogram
-make_plot: make a simple 1d plot
-regression_plot: used for parameter estimation
'''

def save_png2D(x,y,data,path,index,ext,dpi = 300, colmap = 'seismic',savenpy=1,suffix="",print_info=0):
    plt.rcParams['text.usetex'] = False
    fig = plt.figure()
    ax = fig.add_subplot()
    if(print_info):
        print(np.min(data),np.max(data))
    graph = ax.pcolormesh(x,y,data,cmap = colmap,vmin=ext[0],vmax=ext[1])
    if(savenpy):
        np.save(path + f"/frame_{index}{suffix}.npy",data)
    fig.colorbar(graph)
    # fig.savefig(path + f"/snap_{index}{suffix}.png", dpi = dpi)
    dest = path + f"/snap_{index}{suffix}.png"
    # print(dest)
    fig.savefig(dest, dpi = dpi)
    plt.close()

def save_png2D_surface(x,y,data,path,index,ext,dpi = 300, colmap = 'seismic',savenpy=0,suffix=""):
    fig, ax = plt.subplots(subplot_kw={"projection":"3d"})
    print(np.min(data),np.max(data))
    graph = ax.plot_surface(x,y,data,cmap = colmap,vmin=ext[0],vmax=ext[1])
    if(savenpy):
        np.save(path + f"/frame_{index}{suffix}.npy",data)
    fig.colorbar(graph)
    fig.savefig(path + f"/snap_{index}{suffix}.png", dpi = 300)
    plt.close()

def save_png2D_cropped(x,y,data,path,index,ext,crop_x,crop_y,dpi = 300, colmap = 'seismic',savenpy=1):
    fig = plt.figure()
    ax = fig.add_subplot()
    data_cropped = data[crop_x[0]:crop_x[1],crop_y[0]:crop_y[1]]
    graph = ax.pcolormesh(x[crop_x[0]:crop_x[1],crop_y[0]:crop_y[1]],y[crop_x[0]:crop_x[1],crop_y[0]:crop_y[1]],data_cropped,cmap = colmap,vmin=ext[0],vmax=ext[1])
    if(savenpy):
        np.save(path + "/frame_{}_crop.npy".format(index),data_cropped)
    fig.colorbar(graph)
    fig.savefig(path + "/snap_{}_crop.png".format(index), dpi = dpi)
    plt.close()

def save_frame(array_data, x, y, colormap, path):
    fig = plt.figure()
    ax = fig_ani.add_subplot()
    colmap = mpl.colormaps[colormap]
    graph = ax_ani.pcolormesh(x,y,array_data,cmap=colmap,vmin=-min(array_data),vmax=max(array_data))
    fig.colorbar(graph,ax=ax_ani)
    fig.savefig(path)
    plt.close(fig)
    
def save_frame_compare(array_data_true, array_data_predicted, x, y, colormap, path, normalize):
    if(normalize):
        array_data_true = array_data_true/np.max(array_data_true)
        array_data_predicted = array_data_predicted/np.max(array_data_predicted)
    min_true, max_true = np.min(array_data_true), np.max(array_data_true)
    min_pred, max_pred = np.min(array_data_predicted), np.max(array_data_predicted)
    minimum = min([min_true,min_pred])
    maximum = min([max_true,max_pred])
    
    fig, axes = plt.subplots(1,3, figsize=(10,4))
    c = axes[0].pcolormesh(x,y,array_data_true,cmap=colormap,vmin=minimum,vmax=maximum)
    axes[1].pcolormesh(x,y,array_data_predicted,cmap=colormap,vmin=minimum,vmax=maximum)
    axes[2].pcolormesh(x,y,array_data_true - array_data_predicted,cmap=colormap,vmin=minimum,vmax=maximum)
    
    fig.colorbar(c,ax=axes)
    fig.savefig(path)
    plt.close(fig)

def make_hist(datas,path,file_name,title,varnames,xlab,ylab,needLatex=0):
    if(needLatex):
        plt.rcParams['text.usetex'] = True
    fig = plt.figure()
    ax = fig.add_subplot()
    for i in range(len(datas)):
        a = np.hstack(datas[i])
        m = np.mean(datas[i])
        #std = np.std(data)
        #sk = skew(data, bias=True)
        #kurt = kurtosis(data, bias=True)
        #ax.hist(a, bins='auto', label=r'$<{}>$={:.2f}' '\n' '$<{}^2>$={:.2f}' '\n' '$<{}^3>$={:.2f}' '\n' '$<{}^4>$={:.2f}'.format(varname,m,varname,std,varname,sk,varname,kurt))  # arguments are passed to np.histogram
        ax.hist(a, bins='auto', label='<{}>={:.2f}'.format(varnames[i],m))
    ax.set_title(title)
    ax.legend()
    ax.grid()
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    fig.savefig(path + "/{}.png".format(file_name))

def make_plot(x_data, y_data, x_label, y_label, legend, save_data, path, file_name):
    fig = plt.figure()
    ax = fig.add_subplot()
    for i in range(0,len(y_data)):
        ax.plot(x_data,y_data[i],label=legend[i])
    
    if(save_data):
        np.save(path + "/{}_X_DATA.npy".format(file_name),np.array(x_data))
        np.save(path + "/{}_Y_DATA.npy".format(file_name),np.array(y_data))
    
    ax.legend()
    ax.grid()
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    fig.savefig(path + "/{}.png".format(file_name))
    plt.close()

def make_scatter_fit(x_data, y_data, x_label, y_label, legend, save_data, path, file_name):
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.scatter(x_data,y_data,label=legend)
    
    if(save_data):
        np.save(path + "/{}_X_DATA.npy".format(file_name),np.array(x_data))
        np.save(path + "/{}_Y_DATA.npy".format(file_name),np.array(y_data))
    
    z = np.polyfit(x_data,y_data,1)
    # since it is a linear fit we use the x_data to draw the line, otherwise we would need to use np.linspace
    ax.plot(x_data,np.array(x_data)*z[0] + z[1],label=f"fit, m={z[0]:.2f}, q={z[1]:.2f}",color="red",linestyle = "dashed")

    ax.legend()
    ax.grid()
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    fig.savefig(path + "/{}.png".format(file_name))
    plt.close() 

def make_plot_mult(x_datas, y_datas, x_labels, y_labels, legends, save_data, path, file_name,graph_width = 5, sci = 1):
    if(not(len(set([len(x_datas),len(y_datas),len(x_labels),len(y_labels),len(legends)])))):
        raise NotImplementedError("arrays have different sizes")
    
    if(save_data):
        np.save(path + "/{}_X_DATAS.npy".format(file_name),np.array(x_datas))
        np.save(path + "/{}_Y_DATAS.npy".format(file_name),np.array(y_datas))

    num_graphs = len(x_datas)
    fig, axes = plt.subplots(1,num_graphs,figsize=(graph_width*num_graphs,4))
    for j in range(num_graphs):
        for i in range(0,len(y_datas[j])):
            axes[j].plot(x_datas[j],y_datas[j][i],label=legends[j][i])
        
        axes[j].grid()
        axes[j].set_xlabel(x_labels[j])
        axes[j].set_ylabel(y_labels[j])
        if(sci):
            axes[j].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    axes[num_graphs-1].legend()
    fig.savefig(path + "/{}.png".format(file_name))
    plt.close()    
        

def regression_plot(true_labels,predicted_labels,loss,epoch,sigma):
    fig = plt.figure()
    ax = plt.subplot()
    ax.scatter(true_labels,predicted_labels)
    ax.plot(true_labels,true_labels)
    ax.set_xlabel("True parameter")
    ax.set_ylabel("Predicted parameter")
    ax.text(0.05,0.005,"Selected epoch: {}\nTest loss: {:.3E}\nInside 1$\nsigma: {}$".format(epoch,loss,sigma),color="black")
    plt.show()
