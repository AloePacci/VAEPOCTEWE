# Test the model
import sys
sys.path.append('.')
import torch as th 
from PathPlanners.NRRA import WanderingAgent
from PathPlanners.Greedy import GreedyAgent
from Environment.PatrollingEnvironment import DiscreteModelBasedPatrolling
import numpy as np
import multiprocessing as mp
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
from ModelTrain.dataset import StaticDataset
from Models.unet import VAEUnet
import colorcet as cc
import cmasher as cmr
import time
import torch.nn.functional as F
import argparse
import imageio
from pathlib import Path
from FiguresAndScripts.print_figures import Plotter
import os
from matplotlib.patches import Arrow, Circle


SMALL_SIZE = 8
PICO_SIZE = 4
MEDIUM_SIZE = 10
BIGGER_SIZE = 12

# plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
# plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
# plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
# plt.rc('xtick', labelsize=PICO_SIZE)    # fontsize of the tick labels
# plt.rc('ytick', labelsize=PICO_SIZE)    # fontsize of the tick labels
# plt.rc('legend', fontsize=PICO_SIZE)    # legend fontsize
# plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title



argparser = argparse.ArgumentParser(description='Test the model')

argparser.add_argument('--benchmark', type=str, default='cpp_sim', choices=['cpp_sim'],
                    help='The benchmark to use.')
argparser.add_argument('--mapname', type=str, default='acoruna_port', choices=['acoruna_port', 'alamillo', 'ypacarai_map', 'algeciras', 'defuniak'],
                    help='The map to use.')
argparser.add_argument('--vehicle_type', type=str, default='rrna', choices=['rrna', 'greedy'], help='policy the vehicle uses for movement')
argparser.add_argument('--movement_length', type=int, default=4, help='The movement length of the agents.')
argparser.add_argument('--resolution', type=int, default=1, help='The resolution of the environment.')
argparser.add_argument('--model', type=str, default='DynvaeUnet', choices=['DynvaeUnet'], help='The model to use.')
argparser.add_argument('--mapmemory', type=int, default=5, help='How many images to store and look into the future.')
argparser.add_argument('--dynamic', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--random', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--to_svg', type=bool, default=True, help='save dynamic to svg')
argparser.add_argument('--forgetting_factor', type=int, default=0.99, help='The forgetting factor of the agents.')
argparser.add_argument('--max_distance', type=int, default=4000)
argparser.add_argument('--influence_radius', type=int, default=0, help='The influence radius of the agents.')
argparser.add_argument('--n_agents', type=int, default=4, help='The number of agents to use.')
argparser.add_argument('--device', type=int, default=0, help='The device to use.', choices=[-1, 0, 1])
argparser.add_argument('--seed', type=int, default=101, help='The seed to use.')
argparser.add_argument('--n_maps', type=int, default=1, help='The different simulations to run')
argparser.add_argument('--map_depth', type=int, default=300, help='The deep to run a simulation.')
argparser.add_argument('--map_interstep', type=int, default=1, help='The deep to run a simulation.')
argparser.add_argument('--triangular', type=bool, default=False, help='Simulate dynamic')
argparser.add_argument('--predictions_step', type=int, default=5, help='The steps to look ahead in the simulation.')
argparser.add_argument('--dt_sim', type=float, default=0.3, help='The timestep of the simulation')
argparser.add_argument('--kw_sim', type=float, default=1, help='The wind weight of the simulation')
argparser.add_argument('--kc_sim', type=float, default=1, help='The current weights of the simulation')
argparser.add_argument('--gamma_sim', type=float, default=0.3, help='The random weight of the simulation')
argparser.add_argument('--flow_sim', type=float, default=1, help='The random weight of the simulation')
args = argparser.parse_args()

experiment_name = f'Experiment_benchmark_{args.benchmark}__model_{args.model}_{time.strftime("%Y%m%d-%H%M%S")}'
navigation_map = np.genfromtxt(f'Environment/mapas/{args.mapname}.csv', delimiter=' ')
N = args.n_agents
benchmark = args.benchmark
device = 'cpu' if args.device == -1 else f'cuda:{args.device}'
error_mask = th.Tensor(navigation_map) #.to(device) 
if args.mapname == "acoruna_port":
    initial_positions = np.array([[19,6],
                            [5,11],
                            [43,44],
                            [47,11]])
elif args.mapname == "defuniak":
    initial_positions = np.array([[20,20],
                            [72,20],
                            [72,70],
                            [25,70]])
else:
    initial_positions = np.array([[42,32],
                                [50,40],
                                [43,44],
                                [35,45]])
    

model_path = r'runs/article_VAE/general/VAEUnet_cpp_sim_test.pth'
model_path2 = r'runs/article_VAE/defuniak/VAEUnet_cpp_sim_test.pth'
model_path3 = r'runs/article_VAE/triangular/VAEUnet_cpp_sim_test.pth'
model_path4 = r'runs/article_VAE/dispersion/VAEUnet_cpp_sim_test.pth'
model_path5 = r'runs/article_VAE/radius4/generalized/VAEUnet_cpp_sim_test.pth'
model_path6 = r'runs/article_VAE/radius4/defuniak/VAEUnet_cpp_sim_test.pth'
model_path7 = r'runs/article_VAE/radius4/triangular/VAEUnet_cpp_sim_test.pth'
model_path8 = r'runs/article_VAE/radius4/dispersion/VAEUnet_cpp_sim_test.pth'

models = [VAEUnet(input_shape=navigation_map.shape, n_channels_in=args.mapmemory*2, n_channels_out=args.mapmemory, bilinear=False, scale=1).to(device) for i in range(8)]

models[0].load_state_dict(th.load(model_path, map_location=device))
models[1].load_state_dict(th.load(model_path2, map_location=device))
models[2].load_state_dict(th.load(model_path3, map_location=device))
models[3].load_state_dict(th.load(model_path4, map_location=device))
models[4].load_state_dict(th.load(model_path5, map_location=device))
models[5].load_state_dict(th.load(model_path6, map_location=device))
models[6].load_state_dict(th.load(model_path7, map_location=device))
models[7].load_state_dict(th.load(model_path8, map_location=device))

# Test the model
for model in models:
    model.eval()

ex = np.zeros_like(navigation_map)


cmap = cmr.get_sub_cmap('viridis', 0.6, 0.99)

plotter= Plotter()


def clean_gt(gt):
    gt=gt.cpu().detach().numpy()
    gt = np.where(gt > 1/5, 0,gt)
    return th.Tensor(np.asarray(gt)).to(device) #get last maps (as we have from -2*args.mapmemory to 0)


def create_gif(seed):
    files=sorted(os.listdir("temp_fig"))
    frames=[]
    print(files)
    for filename in files:
        frames.append(imageio.imread(f"temp_fig/{filename}"))
    imageio.mimsave(f"FiguresAndScripts/test{seed}.gif", frames, format='GIF', duration=300)
    print(f"created gif test{seed}.png")
    
def generate_trajectory(seed):
    loss_mem=[[] for i in range(10)]
    if args.to_svg:
        Path("temp_fig/").mkdir(parents=True, exist_ok=True)
    real_output_to_print=[]

    env = DiscreteModelBasedPatrolling(n_agents=N,
                                navigation_map_str=args.mapname,
                                initial_positions=initial_positions,
                                model_based=True,
                                movement_length=args.movement_length,
                                resolution=args.resolution,
                                influence_radius=args.influence_radius,
                                forgetting_factor=args.forgetting_factor,
                                max_distance=args.max_distance,
                                benchmark=args.benchmark,
                                dynamic=args.dynamic,
                                reward_type='weighted_idleness',
                                model=args.model,
                                seed=seed,
                                int_observation=True,
                                min_information_importance=0.1,
                                map_memory=args.mapmemory*args.predictions_step,
                                map_interstep = args.map_interstep,
                                prediction_step = 1,
                                triangular=args.triangular,
                                dt_sim= args.dt_sim,
                                kw_sim = args.kw_sim,
                                kc_sim = args.kc_sim,
                                gamma_sim = args.gamma_sim,
                                flow_sim = args.flow_sim
                                )
    env2 = DiscreteModelBasedPatrolling(n_agents=N,
                            navigation_map_str=args.mapname,
                            initial_positions=initial_positions,
                            model_based=True,
                            movement_length=args.movement_length,
                            resolution=args.resolution,
                            influence_radius=4,
                            forgetting_factor=args.forgetting_factor,
                            max_distance=args.max_distance,
                            benchmark=args.benchmark,
                            dynamic=args.dynamic,
                            reward_type='weighted_idleness',
                            model=args.model,
                            seed=seed,
                            int_observation=True,
                            min_information_importance=0.1,
                            map_memory=args.mapmemory*args.predictions_step,
                            map_interstep = args.map_interstep,
                            prediction_step = 1,
                            triangular=args.triangular,
                            dt_sim= args.dt_sim,
                            kw_sim = args.kw_sim,
                            kc_sim = args.kc_sim,
                            gamma_sim = args.gamma_sim,
                            flow_sim = args.flow_sim
                            )
    input_tensor=[] #aux for transform
    env.reset()
    env2.reset()
    if args.vehicle_type == 'rrna':
        agent = {i: WanderingAgent( world=navigation_map, number_of_actions=8, movement_length= args.movement_length, seed=seed) for i in range(N)}
    else:
        agent = {i: GreedyAgent( world=navigation_map, movement_length= args.movement_length, seed=seed) for i in range(N)}

    groundtruth_back=[]
    position_back=[]
    for f in range(args.map_depth):

        fleet_pos=[[i.position] for i in env.fleet.vehicles]
        actions={}
        for i in range(N):
            if args.vehicle_type == 'rrna':
                actions[i] = agent[i].move(env.fleet.vehicles[i].position.astype(int), fleet_pos)
                fleet_pos[i]=fleet_pos[i]+agent[i].action_to_vector(agent[i].action)*args.movement_length
            else:
                actions[i] = agent[i].move(env.fleet.vehicles[i].position.astype(int), env.fleet.idleness_map, fleet_pos)
                fleet_pos[i]=fleet_pos[i]+agent[i].actions[actions[i]]*args.movement_length
        _,_,done,_ = env.step(actions, training=True)
        _,_,done,_ = env2.step(actions, training=True)

        # process the data to VAE input
        # sample_positions=env.fleet.get_last_waypoints() #get drone positions
        sample_positions=np.vstack(np.transpose(np.where(env.fleet.idleness_map == 1)))# get last views from drones  self.idleness_map[]
        sample_positions2=np.vstack(np.transpose(np.where(env2.fleet.idleness_map == 1)))# get last views from drones  self.idleness_map[]
        
        #feed to the VAE to get the corresponding inputs
        env.model.feed(sample_positions, env.ground_truth.read(sample_positions), env.fleet.idleness_map, env.ground_truth.read())
        env2.model.feed(sample_positions2, env.ground_truth.read(sample_positions2), env2.fleet.idleness_map, env.ground_truth.read())
        #wait for VAE to get the neccesary inputs to preprocess

        groundtruth_back.append(env.ground_truth.read().copy())

        position=[[],[]]
        for j in env.fleet.vehicles:
            position[0].append(j.position[1])
            position[1].append(j.position[0])
        position_back.append(position)
        print(f)
        if f<args.mapmemory*args.predictions_step:
            continue

        input_tensor_=[]
        input_tensor_2=[]
        for j in range(args.mapmemory):
            input_tensor_.append(env.model.pred_map_memory[-min(len(env.model.pred_map_memory), (args.mapmemory-j-1)*args.predictions_step+25)]) #we will get from 0 to args.mapmemory while storing 0:args.mapmemory*2
            input_tensor_.append(env.model.actions_memory[-min(len(env.model.actions_memory), (args.mapmemory-j-1)*args.predictions_step+25)])
            input_tensor_2.append(env2.model.pred_map_memory[-min(len(env2.model.pred_map_memory), (args.mapmemory-j-1)*args.predictions_step+25)]) #we will get from 0 to args.mapmemory while storing 0:args.mapmemory*2
            input_tensor_2.append(env2.model.actions_memory[-min(len(env2.model.actions_memory), (args.mapmemory-j-1)*args.predictions_step+25)])
        input_tensor=th.Tensor(np.asarray(input_tensor_)).to(device).unsqueeze(0)
        input_tensor2=th.Tensor(np.asarray(input_tensor_2)).to(device).unsqueeze(0)

        outputs=[]
        for model in models[:4]:
            outputs.append(model.imagine(N=10, x=input_tensor))
        for model in models[4:]:
            outputs.append(model.imagine(N=10, x=input_tensor2))
        mean=[]
        std=[]

        for output in outputs:
            mean.append(output[0].cpu().squeeze(0).detach())
            std.append(output[1].cpu().squeeze(0).detach().numpy())

        error_mask_tiled = th.tile(error_mask, (outputs[0][0].shape[0],1,1))


        gt1 = env.model.pred_map_memory[-25]
        gt2 = env2.model.pred_map_memory[-25] 
        gt1 = th.Tensor(np.asarray(gt1))
        gt2 = th.Tensor(np.asarray(gt2))

        ###########################################################
        # rho 1
        ###########################################################
        gt=groundtruth_back[-25::5]
        gt=th.Tensor(np.asarray(gt)) #.to(device)

        for l in range(4):
            reconstruction_loss=[]
            test_loss=0
            for channel in range(outputs[0][0].shape[0]):
                reconstruction_loss.append(F.mse_loss(mean[l][channel,:,:][error_mask == 1], gt[channel,:,:][error_mask == 1]))
            for k in range(len(reconstruction_loss)):
                test_loss += reconstruction_loss[k].cpu().detach().numpy() * (0.9**k)
            loss_mem[l].append(test_loss)
        ###########################################################
        # rho 4
        ###########################################################
        for l in range(4,8):
            reconstruction_loss=[]
            test_loss=0
            for channel in range(outputs[0][0].shape[0]):
                reconstruction_loss.append(F.mse_loss(mean[l][channel,:,:][error_mask == 1], gt[channel,:,:][error_mask == 1]))
            for k in range(len(reconstruction_loss)):
                test_loss += reconstruction_loss[k].cpu().detach().numpy() * (0.9**k)
            loss_mem[l].append(test_loss)
        ###########################################################
        # static
        ###########################################################
        reconstruction_loss=[]
        test_loss=0
        for channel in range(outputs[0][0].shape[0]):
            reconstruction_loss.append(F.mse_loss(gt1[error_mask==1], gt[channel,:,:][error_mask == 1]))
        for k in range(len(reconstruction_loss)):
            test_loss += reconstruction_loss[k].cpu().detach().numpy() * (0.9**k)
        loss_mem[8].append(test_loss)
        reconstruction_loss=[]
        test_loss=0
        for channel in range(outputs[0][0].shape[0]):
            reconstruction_loss.append(F.mse_loss(gt2[error_mask==1], gt[channel,:,:][error_mask == 1]))
        for k in range(len(reconstruction_loss)):
            test_loss += reconstruction_loss[k].cpu().detach().numpy() * (0.9**k)
        loss_mem[9].append(test_loss)

        if f%5==0:
                # for l in range(len(mean)-1):
                #     plotter.print_separated([mean[l][0]], f"mean_{l}_", increment=False)
                plotter.print_separated([input_tensor_2[0]], f"yhat2_", increment=True)
                plotter.print_separated([input_tensor_[0]], f"yhat_", increment=True)
    np.save(f"losses_{seed}.npy", loss_mem)


orig=args.seed  
offset=0

for _ in range(orig, orig + args.n_maps):

    generate_trajectory(_)