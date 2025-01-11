from torch.utils.data import Dataset
import torch as th
import numpy as np
import argparse
import cmasher as cmr
from pathlib import Path
import imageio
import os
from torch.utils.data import DataLoader
global pause
pause=False
show_raw=False

class StaticDataset(Dataset):

    """ Dataset class for the static environment """

    def __init__(self, path_trajectories, path_gts, transform=None):

        

        self.trajectories = np.load(path_trajectories)
        self.trajectories = self.trajectories.reshape(self.trajectories.shape[0]*self.trajectories.shape[1], self.trajectories.shape[2], self.trajectories.shape[3], self.trajectories.shape[4])
        self.gts = np.load(path_gts)
        self.transform = transform


    def __len__(self):
        
        # The length of the dataset is the number of trajectories times the number of frames in each trajectory
        return len(self.trajectories)

    def __getitem__(self, idx):
        
        # Transform the index to a list
        if th.is_tensor(idx):
            idx = idx.tolist()

        # Get the trajectory of idx
        observation = self.trajectories[idx]

        # Get the ground truth that corresponds to the trajectory
        gt = self.gts[idx // (len(self.trajectories) // len(self.gts))]

        sample = (observation, gt)

        if self.transform:
            sample = (self.transform(sample), self.transform(gt))

        return sample

class DynamicDataset(Dataset):

    """ Dataset class for the static environment """

    def __init__(self, path_list, map_memory=5, prediction_step=2,  transform=None, limit=None ):
        self.map_memory=map_memory
        self.prediction_step=prediction_step
        self.transform = transform
        self.limit=limit
        if isinstance(path_list, str):
            path_list=[path_list]

        print(f"loading {len(path_list)} datasets")

        self.trajectories, self.gts = self.read_dataset(path_list[0])
        for path in path_list[1:]:
            trajectories, gts = self.read_dataset(path)
            self.trajectories=np.concatenate((self.trajectories, trajectories), axis=0)
            self.gts=np.concatenate((self.gts, gts), axis=0)
        print("Shape of the dataset: ", self.trajectories.shape , " " , self.gts.shape)
        
    def __len__(self):
        
        # The length of the dataset is the number of trajectories times the number of frames in each trajectory
        return len(self.trajectories)

    def __getitem__(self, idx):
        
        # Transform the index to a list
        if th.is_tensor(idx):
            idx = idx.tolist()

        # Get the trajectory of idx
        observation = self.trajectories[idx]

        # Get the ground truth that corresponds to the trajectory
        gt = self.gts[idx]

        if self.transform:
            sample = self.transform(observation,gt)
        else:
            sample = (observation, gt)

        return sample
    
    def read_dataset(self, path):

        limit=self.limit
        map_memory=self.map_memory
        prediction_step=self.prediction_step
        if limit is not None and limit !=0:
            database = np.load(path, mmap_mode="r")
            print(f"raw: {database.shape}")
            limit=limit//database.shape[1]
            if "maxiter" in path:
                database = database[:limit,:,:map_memory*prediction_step*2:prediction_step]
            else:
                database = database[:limit]
            database = database.reshape(database.shape[0]*database.shape[1], *database.shape[2:]).astype(float)/255.0
            trajectories =database[:,:map_memory,:2]
            trajectories = trajectories.reshape(trajectories.shape[0], trajectories.shape[1] * trajectories.shape[2], *trajectories.shape[3:]).astype(float)
            gts=database[:,map_memory-1:-1,2]#we want last as value
        else:
            database = np.load(path, mmap_mode="r")
            if "maxiter" in path:
                database = database[:,:,:map_memory*prediction_step*2:prediction_step]
            database = database.reshape(database.shape[0]*database.shape[1], *database.shape[2:]).astype(float)/255.0
            trajectories =database[:,:map_memory,:2]
            trajectories = trajectories.reshape(trajectories.shape[0], trajectories.shape[1] * trajectories.shape[2], *trajectories.shape[3:]).astype(float)
            gts=database[:,map_memory-1:-1,2]#we want last as value
        return trajectories, gts


def create_gif(seed):
    files=sorted(os.listdir("temp_fig"))
    frames=[]
    for filename in files:
        frames.append(imageio.imread(f"temp_fig/{filename}"))
    imageio.mimsave(f"FiguresAndScripts/dataset{seed}.gif", frames, format='GIF', duration=300)
    print(f"created gif dataset{seed}.png")

if __name__ == '__main__':

    # Load the dataset and plot it #

    to_gif=True

    argparser = argparse.ArgumentParser()

    # path_list =["../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak.npy",
    #             "../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_triangular.npy",
    #             "../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_disp.npy"]

    path_list =["../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak.npy"]


    argparser.add_argument('--name', type=str, default="", help='The steps to look ahead in the simulation.')

    args = argparser.parse_args()

    if to_gif:
        Path("temp_fig/").mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    if len(args.name) >3:
        dataset = DynamicDataset(path_list = "../Datasets/"+args.name,
                            prediction_step = 5,
                            transform=None)
        if "acoruna_port" in args.name:
            mask = np.genfromtxt('Environment/mapas/acoruna_port.csv', delimiter=' ')
            filename=args.name[args.name.index("acoruna_port"):-4]
        else:
            mask = np.genfromtxt('Environment/mapas/defuniak.csv', delimiter=' ')
            filename=args.name[args.name.index("defuniak"):-4]
    else:
        if "acoruna_port" in path_list[0]:
            mask = np.genfromtxt('Environment/mapas/acoruna_port.csv', delimiter=' ')
            filename=path_list[0][path_list[0].index("acoruna_port"):-4]
        else:
            mask = np.genfromtxt('Environment/mapas/defuniak.csv', delimiter=' ')
            filename=path_list[0][path_list[0].index("defuniak"):-4]


        dataset = DynamicDataset(path_list = path_list,
                                prediction_step = 5, limit=200,
                                transform=None)
        # dataset = DynamicDataset(path_list = ["../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak.npy"],
        #                         prediction_step = 5,
        #                         transform=None)    

    print("Shape of the dataset: ", dataset.trajectories.shape , " " , dataset.gts.shape)


    dataloader = DataLoader(dataset, batch_size = 64, shuffle = True, num_workers = 0, )
    
    # Show some samples in a 3x3 grid
    if not show_raw:
        fig, axs = plt.subplots(3, 5)
        axs[0][0].set_ylabel("Ŷ")
        axs[1][0].set_ylabel("U")
        axs[2][0].set_ylabel("Y")
        ex = np.zeros_like(mask)
        cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99)


        import cmasher as cmr
        plots=[]
        labels=["t-20","t-15","t-10","t-5","t0"]
        labels2=["t0","t5","t10","t15","t20"]
        for i in range(3):
            for j in range(5):
                # if i==2: 
                axs[i][j].imshow(mask*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - mask, zorder=10)
                axs[i][j].axis("off")
                if i==2:
                    axs[i][j].title.set_text(labels2[j])
                else:
                    axs[i][j].title.set_text(labels[j])
                if i==1:
                    plots.append(axs[i][j].imshow(ex, vmin=0, vmax=1, cmap="gray", alpha = mask))
                else:
                    axs[i][j].imshow(mask, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), alpha = mask)
                    plots.append(axs[i][j].imshow(ex, vmin=0, vmax=1, cmap=cmap, alpha= mask))

        def onclick(event):
            global pause
            if(event.key == "enter"):
                pause=not pause
                print("paused" if pause else "resumed")
                if pause:
                    once=True

        cid = fig.canvas.mpl_connect('key_press_event', onclick)
    counter=0
    batch_nmb=0
    for data in dataloader:

        batch, batch_gt = data
        for i in range(len(batch)):
            counter+=1
            print(counter)
            if show_raw:
                plt.clf()
                plt.imshow(mask*np.NaN, vmin=0, vmax=1, cmap='copper_r', aspect='auto', alpha = 1 - mask, zorder=10)
                ex = np.zeros_like(mask)
                plt.axis("off")
                plt.imshow(ex, cmap=cmr.get_sub_cmap('viridis', 0.30, 0.99), vmin=0, vmax=1, alpha=mask)
                plt.imshow(batch_gt[i][0], cmap=cmr.get_sub_cmap('viridis', 0.60, 0.99), vmin=0, vmax=1, alpha=batch_gt[i][0])
                name=f"temp_fig/{i:03d}.png"
                plt.savefig(name, bbox_inches='tight', pad_inches = 0, dpi=200, transparent=True)
            else:
                for j in range(5):
                    plots[j].set_data(batch[i][j*2])
                    plots[j+5].set_data(batch[i][1+j*2])
                    plots[j+10].set_data(batch_gt[i][j])
                if not to_gif:
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                    plt.pause(0.5)
                    while pause:
                        plt.pause(0.1)
                else:
                    name=f"temp_fig/{i:03d}.png"
                    plt.subplots_adjust(wspace=0.01, hspace=0.2)
                    plt.savefig(name, bbox_inches='tight', pad_inches = 0, dpi=200)
                    plt.savefig(name[:-4]+".pdf")
                    plt.savefig(name)
        if to_gif:
            create_gif(filename+str(batch_nmb))
            batch_nmb+=1
            os.system('rm -rf ' + "temp_fig")

