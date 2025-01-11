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
argparser.add_argument('--device', type=int, default=1, help='The device to use.', choices=[-1, 0, 1])
argparser.add_argument('--seed', type=int, default=0, help='The seed to use.')
argparser.add_argument('--prediction_step', type=int, default=5)
argparser.add_argument('--batch_size', type=int, default=1)
argparser.add_argument('--eval_limit', type=int, default=100)
args = argparser.parse_args()
static=False


            
linear=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak.npy']
disp=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_disp.npy']
triangular=['../../Datasets/dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_triangular.npy']
linear2=['../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak.npy']
disp2=['../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak_disp.npy']
triangular2=['../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak_triangular.npy']

dataset_lin = DynamicDataset(path_list = linear, prediction_step = 5, transform=None, limit=200)
dataset_dis = DynamicDataset(path_list = disp, prediction_step = 5, transform=None, limit=200)
dataset_tri = DynamicDataset(path_list = triangular, prediction_step = 5, transform=None, limit=200)
dataset_lin2 = DynamicDataset(path_list = linear2, prediction_step = 5, transform=None, limit=196)
dataset_dis2 = DynamicDataset(path_list = disp2, prediction_step = 5, transform=None, limit=196)
dataset_tri2 = DynamicDataset(path_list = triangular2, prediction_step = 5, transform=None, limit=196)

dataloader_lin = DataLoader(dataset_lin, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_dis = DataLoader(dataset_dis, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_tri = DataLoader(dataset_tri, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_lin2 = DataLoader(dataset_lin2, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_dis2 = DataLoader(dataset_dis2, batch_size = args.batch_size, shuffle = False, num_workers = 0, )
dataloader_tri2 = DataLoader(dataset_tri2, batch_size = args.batch_size, shuffle = False, num_workers = 0, )

navigation_map = np.genfromtxt(f'../Environment/mapas/{args.mapname}.csv', delimiter=' ')

N = args.n_agents
device = 'cpu' if args.device == -1 else f'cuda:{args.device}'
error_mask = th.Tensor(navigation_map).to(device)

path1="../runs/article_VAE/general"
path2="../runs/article_VAE/radius4/general"


model1 = VAEUnet(input_shape=navigation_map.shape, n_channels_in=args.mapmemory*2, n_channels_out=args.mapmemory, bilinear=False, scale=1).to(device)
model2 = VAEUnet(input_shape=navigation_map.shape, n_channels_in=args.mapmemory*2, n_channels_out=args.mapmemory, bilinear=False, scale=1).to(device)

model1.load_state_dict(th.load(path1+"/"+"VAEUnet_cpp_sim_test.pth", map_location=device))
model2.load_state_dict(th.load(path2+"/"+"VAEUnet_cpp_sim_test.pth", map_location=device))

# Test the model
model1.eval()
model2.eval()


def eval(dataloader, model, static=False):
    loss_mem=[]
    for i, data_test in enumerate(dataloader):
        test_loss=0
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
        loss_mem.append(test_loss)
    return loss_mem
        

tri1= eval(dataloader_tri, model1)
lin1= eval(dataloader_lin, model1)
dis1= eval(dataloader_dis, model1)
tri2= eval(dataloader_tri2, model2)
lin2= eval(dataloader_lin2, model2)
dis2= eval(dataloader_dis2, model2)
statri1 = eval(dataloader_tri, model1, static=True)
stalin1 = eval(dataloader_lin, model1, static=True)
stadis1 = eval(dataloader_dis, model1, static=True)
statri2 = eval(dataloader_tri2, model2, static=True)
stalin2 = eval(dataloader_lin2, model2, static=True)
stadis2 = eval(dataloader_dis2, model2, static=True)

statri1, tri1 = zip(*sorted(zip(statri1, tri1), reverse=True))
stalin1, lin1 = zip(*sorted(zip(stalin1, lin1), reverse=True))
stadis1, dis1 = zip(*sorted(zip(stadis1, dis1), reverse=True))
statri2, tri2 = zip(*sorted(zip(statri2, tri2), reverse=True))
stalin2, lin2 = zip(*sorted(zip(stalin2, lin2), reverse=True))
stadis2, dis2 = zip(*sorted(zip(stadis2, dis2), reverse=True))

# static1 = [*stadis1, np.NaN, *statri1 ,np.NaN,  *stalin1]
# static2 = [*stadis2, np.NaN, *statri2 ,np.NaN,  *stalin2]
# dynamic1= [*dis1, np.NaN, *tri1, np.NaN, *lin1]
# dynamic2= [*dis2, np.NaN, *tri2, np.NaN, *lin2]

# plt.plot(static1, label="Baseline ρ=1")
# plt.plot(static2, label="Baseline ρ=4")
# plt.plot(dynamic1, label="VAE-UNet ρ=1")
# plt.plot(dynamic2, label="VAE-UNet ρ=4")

# plt.rc('axes', titlesize=28)     # fontsize of the axes title
# plt.rc('axes', labelsize=28)    # fontsize of the x and y labels
# plt.rc('ytick', labelsize=28)    # fontsize of the tick labels
# plt.rc('legend', fontsize=28)    # legend fontsize

fig, axs = plt.subplots(1,3, sharey=True, figsize=(9, 3))


statri1, tri1 = zip(*sorted(zip(statri1, tri1), reverse=True))
stalin1, lin1 = zip(*sorted(zip(stalin1, lin1), reverse=True))
stadis1, dis1 = zip(*sorted(zip(stadis1, dis1), reverse=True))
statri2, tri2 = zip(*sorted(zip(statri2, tri2), reverse=True))
stalin2, lin2 = zip(*sorted(zip(stalin2, lin2), reverse=True))
stadis2, dis2 = zip(*sorted(zip(stadis2, dis2), reverse=True))


axs[1].plot(statri1, label="Baseline ρ=1")
axs[1].plot(statri2, label="Baseline ρ=4")
axs[1].plot(tri1, label="VAE-UNet ρ=1")
axs[1].plot(tri2, label="VAE-UNet ρ=4")
axs[2].plot(stalin1, label="Baseline ρ=1")
axs[2].plot(stalin2, label="Baseline ρ=4")
axs[2].plot(lin1, label="VAE-UNet ρ=1")
axs[2].plot(lin2, label="VAE-UNet ρ=4")
axs[0].plot(stadis1, label="Baseline ρ=1")
axs[0].plot(stadis2, label="Baseline ρ=4")
axs[0].plot(dis1, label="VAE-UNet ρ=1")
axs[0].plot(dis2, label="VAE-UNet ρ=4")


# axs[0].legend(loc='upper right')
# axs[1].legend(loc='upper right')
axs[2].legend(bbox_to_anchor=(1.05, 0.7), fancybox=True,)
axs[0].set_title("Circular Expansion")
axs[0].set_yscale('log')
axs[1].set_title("Triangular Dispersion")
axs[1].set_yscale('log')
axs[2].set_title("Linear Dispersion")
axs[2].set_yscale('log')
axs[0].grid(True, which="both", axis="y")   
axs[1].grid(True, which="both", axis="y")
axs[2].grid(True, which="both", axis="y")
axs[0].set_xticks([])
axs[1].set_xticks([])
axs[2].set_xticks([])


plt.tight_layout()
fig.savefig("test.pdf")
fig.savefig("test.png")
