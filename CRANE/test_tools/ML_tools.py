import numpy as np
import torch
from src.dataloaders import TabulatedSeries
from torchvision import transforms

class TabulatedSeries_v2(TabulatedSeries):
    def __init__(self, table_path, energy_path, params_num=0, transform=None, rotation=True, reflections = (False, False), translation=True, rotation_90=False, rotation_order=0, cropkey=True, crop_lim=(0.25,0.75), bootstrap_loader=False, twin_image=False):
        super(TabulatedSeries_v2, self).__init__(table_path = table_path)
        self.energy_path = energy_path
        
        self.params_num     = params_num
        self.table_path     = table_path
        self.transform      = transform
        
        self.rotation       = rotation
        self.rotation_90    = rotation_90
        self.rotation_order = rotation_order
        
        self.reflectionX    = reflections[0]
        self.reflectionY    = reflections[1]
        self.translation    = translation
        
        self.cropkey        = cropkey
        self.crop_lim       = crop_lim
        
        self.bootstrap_loader = bootstrap_loader
        
        self.twin_image     = twin_image
        
        if(not(energy_path.endswith(".txt"))):
            raise NotImplementedError(f'the path of the energy file has an unvalid extension')
        
        with open(self.energy_path,'r') as table_file:
            self.energy_table  = table_file.readlines()
            self.energy_length = len(self.energy_table)
        
    def pick_energy(self, idx):
        table_line = self.energy_table[idx]
        #splitted_line = table_line.split()
        #print(table_line)
        energy_data = torch.from_numpy(np.load(table_line[:-1]))
        return energy_data
        
    def __getitem__(self, idx):
        
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        if self.extension == 'png':
            image1, params = self.pick_image(idx)
        elif self.extension == 'npy':
            image1, params = self.pick_npy(idx)
            #print(idx)
            en = self.pick_energy(idx)
        else:
            raise NotImplementedError( f'Dataset format is not .png nor .npy... Aborting.' )
        
        if self.twin_image:
            
            good_image = False
            
            while not good_image:
                                
                image2, params2 = self.pick_image( torch.randint(self.length,(1,)).item() )
                
                vertical = torch.randint(image1.shape[-1], (1,)).item()
                horizontal = torch.randint(image1.shape[-2],(1,)).item()
                
                image2 = torch.roll( image2, (vertical, horizontal), dims=(-1,-2) )
                
                image = image1 + image2
                
                if torch.max(image)-1 <= 1e-3:
                    good_image = True
        
        else:
            image = image1
        
        if self.params_num == 0:    return image, en
        else:                       return image, [float(param) for param in params], en

class test_model():
    def __init__(self,model_class,model_name,width,steps,unit_cell_length):
        self.model_class = model_class
        self.path = "train_logs/" + model_name
        self.width = width
        self.steps = steps
        self.unit_cell_length = unit_cell_length

#This function evaluates the training and validation losses at different epochs and it returns the model with the optimal parameters among those trained (that is, it selects the epoch with the lowest validation loss and returns the corrisponding model for that epoch)
def compare_losses(path,model_class,results_file,device="cuda",apply_div=True):
    train = []
    valid=[]
    #Evaluate training loss
    with open(path + "/train_loss.txt") as f:
        arr = f.read().split()
        for elem in arr:
            train.append(float(elem))
    
    #Evaluate validation loss
    with open(path + "/valid_loss.txt") as f:
        arr = f.read().split()
        for elem in arr:
            valid.append(float(elem))

    count = 0
    tot = len(valid)
    
    #Compare validation loss with training loss
    for i in range(0,tot):
        if(valid[i]>train[i-1]):
            count+=1

    min_valid = np.argmin(valid)
    min_train = np.argmin(train)

    #Path of the model parameters relative to the lowest possible validation loss 8"min_valid")
    model_path = path + "/model/epoch_" + str(min_valid) + ".pt"

    print("Chosen model path: " + model_path)
    print("The validation loss was higher " + str(count) + "/" + str(tot) +" times")
    print("The validation loss has a minimum at epoch " + str(min_valid)+ ", value: " + str(valid[min_valid]))
    print("The training loss has a minimum at epoch " + str(min_train)+ ", value: " + str(train[min_train]))
    
    with open(results_file, "a") as f:
        print("Chosen model path: " + model_path, file=f)
        print("The validation loss was higher " + str(count) + "/" + str(tot) +" times", file=f)
        print("The validation loss has a minimum at epoch " + str(min_valid)+ ", value: " + str(valid[min_valid]), file=f)
        print("The training loss has a minimum at epoch " + str(min_train)+ ", value: " + str(train[min_train]), file=f)
    
    # Define model and put to device
    model = model_class(
        hidden_units        = 2,
        input_channels      = 1, # this is hardcoded for the moment... waiting for multidimensional data!
        output_channels     = None,
        hidden_channels     = 16,
        kernel_size         = 5,
        padding_mode        = "circular",
        separable           = False,
        bias                = True,
        divergence          = apply_div,
        num_params          = 0,
        dropout             = False,
        dropout_prob        = None
        )

    if(device=="cuda"):
        model.load_state_dict(torch.load(model_path))
    else:
        model.load_state_dict(torch.load(model_path,map_location=torch.device('cpu')))

    return model
    
#This function returns a dataloader associated with a given filename that contains the paths to the snapshots for each evolution (for instance the files I usually call train_file_rand.txt, valid_file_rand.txt, test_file_rand.txt) 
def get_dataloader(filename):
    transform = transforms.Compose(
                [
                    transforms.Grayscale(),
                    transforms.Resize(128),
                    transforms.ToTensor()
                ]
            )

    dataset = TabulatedSeries(
                    table_path          = filename,
                    params_num          = 0,
                    transform           = transform,
                    translation         = False,
                    rotation            = False,
                    rotation_90         = False,
                    reflections         = (False, False),
                    cropkey             = False,
                    crop_lim            = None,
                    bootstrap_loader    = False,
                    twin_image          = False
                    )

    dataloader = torch.utils.data.DataLoader(
                    dataset = dataset,
                    batch_size      = 1,
                    shuffle         = False,
                    num_workers     = 4,
                    pin_memory      = True
                    )
    return dataloader

def get_dataloader_v2(evo_data,energy_data):
    transform = transforms.Compose(
                [
                    transforms.Grayscale(),
                    transforms.Resize(128),
                    transforms.ToTensor()
                ]
            )

    dataset = TabulatedSeries_v2(
                    table_path          = evo_data,
                    energy_path         = energy_data,
                    params_num          = 0,
                    transform           = transform,
                    translation         = False,
                    rotation            = False,
                    rotation_90         = False,
                    reflections         = (False, False),
                    cropkey             = False,
                    crop_lim            = None,
                    bootstrap_loader    = False,
                    twin_image          = False
                    )

    dataloader = torch.utils.data.DataLoader(
                    dataset = dataset,
                    batch_size      = 1,
                    shuffle         = False,
                    num_workers     = 4,
                    pin_memory      = True
                    )
    return dataloader
