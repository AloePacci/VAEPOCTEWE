# Test the model
import sys
sys.path.append('.')
import torch as th 
import numpy as np
sys.path.append("../")
import torch.nn.functional as F
from ModelTrain.dataset import DynamicDataset
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.utils.tensorboard as tb
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from Models.unet import VAEUnet
import matplotlib.pyplot as plt
from ModelTrain.dataset import DynamicDataset
import cmasher as cmr
import os
import time
import argparse

argparser = argparse.ArgumentParser(description='Test the model')

argparser.add_argument('--mapname', type=str, default='defuniak', choices=['acoruna_port', 'alamillo', 'ypacarai_map', 'algeciras', "defuniak"],
                    help='The map to use.')
argparser.add_argument('--mapmemory', type=int, default=5, help='How many images to store and look into the future.')
argparser.add_argument('--dynamic', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--random', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--forgetting_factor', type=int, default=0.99, help='The forgetting factor of the agents.')
argparser.add_argument('--max_distance', type=int, default=400)
argparser.add_argument('--influence_radius', type=int, default=2, help='The influence radius of the agents.')
argparser.add_argument('--n_agents', type=int, default=4, help='The number of agents to use.')
argparser.add_argument('--device', type=int, default=0, help='The device to use.', choices=[-1, 0, 1])
argparser.add_argument('--seed', type=int, default=0, help='The seed to use.')
argparser.add_argument('--prediction_step', type=int, default=5)
argparser.add_argument('--batch_size', type=int, default=64)
argparser.add_argument('--eval_limit', type=int, default=100)
args = argparser.parse_args()
static=False

path="../runs/article_VAE/"
found=False
while not found:
    files = os.listdir(path)
    for file in files:
        if "VAEUnet_cpp_sim_test.pth" in file:
            found=True
    if not found:
        available=["static", "back"]
        for file in files:
            available.append(file)
        if len(available) ==3:
            aux=available[2]
        else:
            print("select a file from")
            print(available)
            aux=input()

        #check the one that looks similar
        index=-1
        for i in range(len(available)):
            if aux in available[i] and index != -2:
                if index ==-1:
                    index=i
                else:
                    index=-2
        if index>=0:
            aux=available[index]
            name=aux

        if aux=="static":
            static=True
            break
        elif aux=="back":
            path="/".join(path.split("/")[:-2])
            continue
        if os.path.exists(path+aux):
            path+=aux
        elif os.path.exists(path+'/'+aux):
            path+="/"+aux
        else:
            print("wrong input")

            
general = ['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_influence4.npy',
            "../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_disp_influence4.npy",
            "../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_triangular_influence4.npy",
            ]

linear=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_influence4.npy']
disp=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_disp_influence4.npy']
triangular=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_triangular_influence4.npy']

dataset_gen = DynamicDataset(path_list = general, prediction_step = 5, transform=None, limit=None)
dataset_lin = DynamicDataset(path_list = linear, prediction_step = 5, transform=None, limit=None)
dataset_dis = DynamicDataset(path_list = disp, prediction_step = 5, transform=None, limit=None)
dataset_tri = DynamicDataset(path_list = triangular, prediction_step = 5, transform=None, limit=None)

dataloader_gen = DataLoader(dataset_gen, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_lin = DataLoader(dataset_lin, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_dis = DataLoader(dataset_dis, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_tri = DataLoader(dataset_tri, batch_size = args.batch_size, shuffle = False, num_workers = 0, )

navigation_map = np.genfromtxt(f'../Environment/mapas/{args.mapname}.csv', delimiter=' ')

N = args.n_agents
device = 'cpu' if args.device == -1 else f'cuda:{args.device}'
error_mask = th.Tensor(navigation_map).to(device)


if not static:
    model = VAEUnet(input_shape=navigation_map.shape, n_channels_in=args.mapmemory*2, n_channels_out=args.mapmemory, bilinear=False, scale=1).to(device)

    model.load_state_dict(th.load(path+"/"+"VAEUnet_cpp_sim_test.pth", map_location=device))

    # Test the model
    model.eval()


def eval(dataloader):
    recon_loss_sum=[[0],[0],[0],[0],[0]]
    loss_mem=[]
    test_loss=0
    for i, data_test in enumerate(dataloader):
        reconstruction_loss = []
        _batch, batch_gt = data_test
        # Transform the batch to a float Tensor for the model
        batch = th.Tensor(_batch).float().to(device)
        batch_gt = th.Tensor(batch_gt).float().to(device)
        # Forward pass
        if static == True:
            output = batch[:,-2,:,:]
            output = th.tile(output.unsqueeze(1), (1,5,1,1))
        else:
            output = model.forward_with_prior(batch)
        # Compute the loss
        error_mask_tiled = th.tile(error_mask, (output.shape[0],1,1))
        # test_loss += F.mse_loss(output[error_mask_tiled == 1], batch_gt[error_mask_tiled == 1]).item()
        #compute second loss just for logging
        # print(output.shape)
        # print(error_mask_tiled.shape)
        # print(batch_gt.shape)

        for channel in range(output.shape[1]):
            reconstruction_loss.append(F.mse_loss(output[:,channel,:,:][error_mask_tiled == 1], batch_gt[:,channel,:,:][error_mask_tiled == 1]))

        for k in range(len(reconstruction_loss)):
            test_loss += reconstruction_loss[k].cpu().detach().numpy()
            recon_loss_sum[k]+=reconstruction_loss[k].cpu().detach().numpy()

    test_loss = test_loss / len(dataloader) #TODO: Sometimes test_Loss is NaN
    return test_loss,recon_loss_sum
        

gen= eval(dataloader_gen)
tri= eval(dataloader_tri)
lin= eval(dataloader_lin)
dis= eval(dataloader_dis)




print("Losses are:")
print(f"Linear Dataset: {lin[0]}")
print(f"Triangular Dataset: {tri[0]}")
print(f"Dispersion Dataset: {dis[0]}")
print(f"General Dataset: {gen[0]}")
print(f"by timestamp:\n {gen[1]}")
if "triangular" in name:
    print(f"by timestamp specific:\n {tri[1]}")
elif "dispersion" in name:
    print(f"by timestamp specific:\n {dis[1]}")
elif "defuniak" in name:
    print(f"by timestamp specific:\n {lin[1]}")

