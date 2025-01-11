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
import os
from matplotlib.patches import Arrow, Circle
from FiguresAndScripts.print_figures import Plotter


argparser = argparse.ArgumentParser(description='Test the model')

argparser.add_argument('--benchmark', type=str, default='cpp_sim', choices=['cpp_sim'],
                    help='The benchmark to use.')
argparser.add_argument('--mapname', type=str, default='acoruna_port', choices=['acoruna_port', 'alamillo', 'ypacarai_map', 'algeciras', 'defuniak'],
                    help='The map to use.')
argparser.add_argument('--vehicle_type', type=str, default='rrna', choices=['rrna', 'greedy'], help='policy the vehicle uses for movement')
argparser.add_argument('--destfoldindex', type=str, default='', help='policy the vehicle uses for movement')
argparser.add_argument('--modelpath', type=str, default='', help='network model path')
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
argparser.add_argument('--device', type=int, default=1, help='The device to use.', choices=[-1, 0, 1])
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
error_mask = th.Tensor(navigation_map)
N = args.n_agents
benchmark = args.benchmark
device = 'cpu' if args.device == -1 else f'cuda:{args.device}'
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
    
if args.modelpath == "":
    # model_path = r'runs/article_VAE/defuniak/VAEUnet_cpp_sim_test.pth'
    model_path = r'runs/article_VAE/general/VAEUnet_cpp_sim_test.pth'
    # model_path = r'runs/article_VAE/triangular/VAEUnet_cpp_sim_test.pth'
    # model_path = r'runs/article_VAE/dispersion/VAEUnet_cpp_sim_test.pth'
else:
    model_path = args.modelpath

model = VAEUnet(input_shape=navigation_map.shape, n_channels_in=args.mapmemory*2, n_channels_out=args.mapmemory, bilinear=False, scale=1).to(device)

model.load_state_dict(th.load(model_path, map_location=device))

# Test the model
model.eval()


plotter= Plotter(figsize=(10,10))
ex = np.zeros_like(navigation_map)


def clean_gt(gt):
    gt=gt.cpu().detach().numpy()
    gt = np.where(gt > 1/5, 0,gt)
    return th.Tensor(np.asarray(gt)).to(device) #get last maps (as we have from -2*args.mapmemory to 0)

def generate_trajectory(seed):
    seed = np.random.randint(0, 1000000)
    if args.to_svg:
        Path(f"temp_fig"+ args.destfoldindex + "/").mkdir(parents=True, exist_ok=True)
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
    input_tensor=[] #aux for transform
    env.reset()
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

        # process the data to VAE input
        # sample_positions=env.fleet.get_last_waypoints() #get drone positions
        sample_positions=np.vstack(np.transpose(np.where(env.fleet.idleness_map == 1)))# get last views from drones  self.idleness_map[]
        
        #feed to the VAE to get the corresponding inputs
        env.model.feed(sample_positions, env.ground_truth.read(sample_positions), env.fleet.idleness_map, env.ground_truth.read())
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
        for j in range(args.mapmemory):
            input_tensor_.append(env.model.pred_map_memory[-min(len(env.model.pred_map_memory), (args.mapmemory-j-1)*args.predictions_step+25)]) #we will get from 0 to args.mapmemory while storing 0:args.mapmemory*2
            input_tensor_.append(env.model.actions_memory[-min(len(env.model.actions_memory), (args.mapmemory-j-1)*args.predictions_step+25)])
        input_tensor=th.Tensor(np.asarray(input_tensor_)).to(device).unsqueeze(0)

        output = model.imagine(N=10, x=input_tensor)
        # print([output[0].shape, output[1].shape])

        mean = output[0].cpu().squeeze(0).detach().numpy()
        std=output[1].cpu().squeeze(0).detach().numpy()

        # plotter.print_evolution(input_tensor_,mean,groundtruth_back[f-25:f], position_back[f-25], verbose=False, destfolder=f"temp_fig{args.destfoldindex}/")
        # plotter.print_evolution_variance(input_tensor_,mean,groundtruth_back[f-25:f], position_back[f-25],std, verbose=False)
        # plotter.print_output_error(input_tensor_,mean,groundtruth_back[f-25:f], position_back[f-25], verbose=False)
        if f%5==0:
            plotter.print_separated([env.ground_truth.read()], "mapY", increment=False)
            plotter.print_separated([env.model.actions_memory[-1]], "mapU",cmap="gray", increment=False)
            plotter.print_separated([mean[0]], "mapout", increment=False)
            plotter.print_separated([env.model.pred_map_memory[-1]], "mapYhat")

orig=args.seed  
offset=0

for _ in range(orig, orig + args.n_maps):
    generate_trajectory(_)