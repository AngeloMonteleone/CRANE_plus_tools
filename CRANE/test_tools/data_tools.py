import numpy as np
import torch

def map_to_unit(field):
    a = np.min(field)
    b = np.max(field)
    ret = field.copy()
    for i in range(len(field)):
        for j in range(len(field[i])):
            ret[i][j] = (field[i][j]-a)/(b-a)
    return ret
            
def IoU(field_1,field_2):
    field_1 = map_to_unit(field_1)
    field_2 = map_to_unit(field_2)
    prod = field_1 * field_2
    den = np.maximum(field_1,field_2)
    return np.mean(prod)/np.mean(den**2)
    
def check_monotonicity(energy):
    greater_count = 0
    for i in range(1,len(energy)):
        if(energy[i]>energy[i-1]):
            greater_count+=1
    return greater_count

def apply_dual(feature):
    return torch.ones_like(feature)-feature

def apply_sharpness(feature):
    f = lambda x: np.float32(0) if x<0.5 else np.float32(1)
    #apply operation element_wise
    return torch.tensor(np.vectorize(f)(feature))

def apply_noise(feature,mean=0,sigma=0.01):
    #f = lambda x: x + np.float32(np.random.normal(loc=mean,scale=sigma,size=1))
    correct = lambda x: np.float32(1) if(x>1) else (np.float32(0) if(x<0) else x)
    return torch.tensor(np.vectorize(correct)(feature + sigma*torch.randn(feature.size())))
