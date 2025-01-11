import sys
sys.path.append('.')
from PathPlanners.LawnMower import LawnMowerAgent
from PathPlanners.Greedy import GreedyAgent
from PathPlanners.NRRA import WanderingAgent
from Environment.PatrollingEnvironment import DiscreteModelBasedPatrolling
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
import argparse
from datetime import datetime
import time

# Define the parameters of the environment

argparser = argparse.ArgumentParser()

argparser.add_argument('--frameskip', type=int, default=40)
argparser.add_argument('--max_frames', type=int, default=200)
argparser.add_argument('--N_episodes', type=int, default=5)
argparser.add_argument('--max_distance', type=int, default=400000)
argparser.add_argument('--parallel', type=bool, default=False)
argparser.add_argument('--set', type=str, default='test', choices=['train', 'test', 'posttest'])
argparser.add_argument('--vehicle_type', type=str, default='rrna', choices=['rrna', 'greedy'], help='policy the vehicle uses for movement')

argparser.add_argument('--benchmark', type=str, default='cpp_sim', choices=['cpp_sim'],
                    help='The benchmark to use.')
argparser.add_argument('--mapmemory', type=int, default=5, help='How many images to store and look into the future.')
argparser.add_argument('--mapname', type=str, default='acoruna_port', choices=['acoruna_port', 'alamillo', 'ypacarai_map', 'algeciras', 'defuniak'],
                    help='The map to use.')
argparser.add_argument('--seed', type=int, default=0, help='The seed to use.')
argparser.add_argument('--plot', type=bool, default=False, help='whether to plot')
argparser.add_argument('--n_agents', type=int, default=4, help='The number of agents to use.')
argparser.add_argument('--movement_length', type=int, default=4, help='The movement length of the agents.')
argparser.add_argument('--resolution', type=int, default=1, help='The resolution of the environment.')
argparser.add_argument('--influence_radius', type=int, default=4, help='The influence radius of the agents.')
argparser.add_argument('--forgetting_factor', type=float, default=0.99, help='The forgetting factor of the agents.')
argparser.add_argument('--dt_sim', type=float, default=0.3, help='The timestep of the simulation')
argparser.add_argument('--model', type=str, default='DynvaeUnet', choices=['DynvaeUnet'], help='The model to use.')
argparser.add_argument('--dynamic', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--fulldataset', type=bool, default=False, help='Simulate dynamic')
argparser.add_argument('--triangular', type=bool, default=False, help='Simulate dynamic')
argparser.add_argument('--random', type=bool, default=True, help='Simulate dynamic')
argparser.add_argument('--predictions_step', type=int, default=5, help='The steps to look ahead in the simulation.')
argparser.add_argument('--kw_sim', type=float, default=1, help='The wind weight of the simulation')
argparser.add_argument('--kc_sim', type=float, default=1, help='The current weights of the simulation')
argparser.add_argument('--gamma_sim', type=float, default=0.3, help='The random weight of the simulation')
argparser.add_argument('--flow_sim', type=float, default=1, help='The random weight of the simulation')
args = argparser.parse_args()



def generate_trajectory(seed):
        np.random.seed(seed)

        """ Play a game with the environment and return the trajectory of the agents and the ground truth """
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
                                        map_memory=args.mapmemory,
                                        prediction_step = 1,
                                        triangular=args.triangular,
                                        dt_sim= args.dt_sim,
                                        kw_sim = args.kw_sim,
                                        kc_sim = args.kc_sim,
                                        gamma_sim = args.gamma_sim,
                                        flow_sim = args.flow_sim
                                        )

        env.reset()

        if args.vehicle_type == 'rrna':
            agent = {i: WanderingAgent( world=navigation_map, number_of_actions=8, movement_length= args.movement_length, seed=seed) for i in range(N)}
        else:
            agent = {i: GreedyAgent( world=navigation_map, movement_length= args.movement_length, seed=seed) for i in range(N)}

        t = 0

        frame_number = np.random.choice(np.arange(args.mapmemory*2*args.predictions_step+1, max_frames), size = max_frames//frameskip, replace=False)
        data_tensor=[] #aux for transform
        data_tensor_=[]
        
        if(args.plot):
            import cmasher as cmr
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(3, 5, figsize = (10, 10))
            ex = np.zeros_like(navigation_map)
            cmap = cmr.get_sub_cmap('cmr.toxic', 0.30, 0.99)
            plots=[]
            for i in range(3):
                for j in range(5):
                    # if i==2: 
                    axs[i][j].imshow(navigation_map, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - navigation_map, zorder=10)
                    plots.append(axs[i][j].imshow(ex, vmin=0, vmax=1, cmap=cmap))

        while t < max_frames + 1:
            if t in frame_number and args.random:
                save=True
            elif t % frameskip == 0 and not args.random:
                save=True
            else:
                save=False
            t += 1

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
            # env.model.feed(sample_positions, env.ground_truth.read(sample_positions), env.fleet.idleness_map, env.ground_truth.read())
            env.model.pre_model.update(sample_positions, env.ground_truth.read(sample_positions))
            data_tensor.append([env.model.pre_model.predict().copy(), env.fleet.idleness_map.copy(), env.ground_truth.read().copy()])

            #wait for VAE to get the neccesary inputs to preprocess
            if len(data_tensor)<args.mapmemory*2*args.predictions_step:
                continue #wait till completely feeding
            


            # save input tensors to VAE
            # env.model.pred_map_memory has the memory maps stored
            # env.model.actions_memory has the log of drone positions with forgetting factor
            # env.model.gt_memory has the ground truths stored
            if save:
                if args.fulldataset:
                    data_tensor_.append(data_tensor.copy())
                else:
                    data_tensor_.append(data_tensor[::args.predictions_step].copy())
            data_tensor.pop(0)
            if args.plot:
                for j in range(5):
                    plots[j].set_data(data_tensor[j][0])
                    plots[j+5].set_data(data_tensor[j][1])
                    plots[j+10].set_data(data_tensor[j][2])
                fig.canvas.draw()
                plt.pause(0.01)
        print(f'Map {seed} executed', flush=True)

        return data_tensor_


if __name__ == "__main__":

    experiment_name = f'Experiment_benchmark_{args.benchmark}__model_{args.model}_{time.strftime("%Y%m%d-%H%M%S")}'
    navigation_map = np.genfromtxt(f'Environment/mapas/{args.mapname}.csv', delimiter=' ')

    N = args.n_agents
    frameskip = args.frameskip
    max_frames = args.max_frames
    N_episodes = args.N_episodes
    parallel = args.parallel
    benchmark = args.benchmark
    dataset = args.set
    start=datetime.now()
    if args.mapname == "acoruna_port":
        initial_positions = np.array([[19,6],
                                [5,11],
                                [43,44],
                                [47,11]])
    elif args.mapname == "defuniak":
        initial_positions = np.array([[20,20],
                                [80,20],
                                [80,70],
                                [20,70]])
    else:
        initial_positions = np.array([[42,32],
                                    [50,40],
                                    [43,44],
                                    [35,45]])


    # Create a Pool of sub-processes
    print(f"creating dataset at {datetime.today()}")

    orig=10000
    if dataset == 'train':
        seed_start = orig
        seed_end = orig+N_episodes
    elif dataset == 'test':
        seed_start = orig*10 + N_episodes*2
        seed_end =  orig*10 + N_episodes*3
    elif dataset == 'posttest':
        seed_start = orig*20 + N_episodes*4
        seed_end = orig*20 + N_episodes*5


    if True:
        # Create a Pool of sub-processes
        pool = mp.Pool(40)
        # Generate the trajectories in parallel imap returns an iterator
        trajectories = pool.imap_unordered(generate_trajectory, tqdm(range(seed_start, seed_end)))
        # Close the pool
        pool.close()
    else:
        trajectories = []
        for i in tqdm(range(seed_start, seed_end)):
            trajectories.append(generate_trajectory(i))
            afterquery=datetime.now()
            difference = afterquery - start
            start=afterquery
            print(f"iter {i-seed_start} after  {difference.seconds}.{difference.microseconds}")
            



    data=[]
    for mapa in trajectories:
        data.append(mapa)
        
    print(f"obs {len(data)}")

    data = np.asarray(data)
    # Save the trajectories 
    print(f"saving {data.shape}")
    from pathlib import Path
    Path("ModelTrain/Data/").mkdir(parents=True, exist_ok=True)
    if args.fulldataset:
        file_name = 'ModelTrain/Data/dataset_' + benchmark + '_' + dataset+ "_" + str(args.vehicle_type) + "_mem"+ str(args.mapmemory) + "_maxiter" + str(args.predictions_step*args.mapmemory) + "_" + args.mapname + ("_disp" if args.kw_sim == 0 and not args.triangular else "") + ("_triangular" if args.triangular else "")  + '.npy'
    else:
        file_name = 'ModelTrain/Data/dataset_' + benchmark + '_' + dataset+ "_" + str(args.vehicle_type) + "_mem"+ str(args.mapmemory) + "_iter" + str(args.predictions_step) + "_" + args.mapname + ("_disp" if args.kw_sim == 0 and not args.triangular else "") + ("_triangular" if args.triangular else "") + f"_influence{args.influence_radius}" + '.npy'
    np.save(file_name, (data * 255.0).astype(np.uint8))
    print(f"dataset created at {datetime.today()} saved in {file_name}")









