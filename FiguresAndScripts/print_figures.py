# Test the model
import sys
sys.path.append('.')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
import colorcet as cc
import cmasher as cmr
from datetime import datetime
import argparse
from pathlib import Path
import os
from matplotlib.patches import Arrow, Circle
import moviepy as mpy



default_savefig = True
default_map ="defuniak"
default_filetype = ".png"

SMALL_SIZE = 8
PICO_SIZE = 4
MEDIUM_SIZE = 10
BIGGER_SIZE = 12

def sorter(string):
    number="0123456789"
    res=""
    for i in string:
        if i in number:
            res+=i
    return int(res)

def to_gif():
    found=False
    path="."
    while not found:
        files = os.listdir(path)
        available=["do", "back"]
        for file in files:
            if "." not in file:
                available.append(file)
        print(f"we are in {path} select a file from")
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
        if aux=="do":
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
    files=os.listdir(path)
    available=[]
    for i in files:
        if ".png" in i:
            available.append(i)
    available=sorted(available, key=sorter)
    if len(i)>0:
        print("Choose a gif name: ")
        name=input().split(".")[0]
        clips = [mpy.ImageClip(f"{path}/{i}", transparent = False).with_duration(0.2)
                    for i in available]
        concat_clip = mpy.concatenate_videoclips(clips, method="compose")
        concat_clip.write_gif(f"{name}.gif", fps=2)
        print(f"created gif '{name}.gif'")
    else:
        print("No images to make a gif from")

def remove_tempfig():
    os.system('rm -rf ' + "temp_fig")


class Plotter():
    def __init__(self, figsize=None, mapname=default_map):
        if figsize is not None:
            self.fig, self.ax = plt.subplots(figsize=figsize)
        else:
            self.fig, self.ax = plt.subplots()
        self.navigation_map = np.genfromtxt(f'Environment/mapas/{mapname}.csv', delimiter=' ')
        self.ex = np.zeros_like(self.navigation_map)
        # self.fig.set_size_inches(10, 10)
        # self.ax.set_aspect('equal')
        # self.ax.axis('off')
        # self.ax.set_xlim([0, 1])
        # self.ax.set_ylim([0, 1])
        # self.ax.set_xticks([])
        # self.ax.set_yticks([])
        self.print_number=0
        plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=PICO_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=PICO_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=PICO_SIZE)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
        self.cid = self.fig.canvas.mpl_connect('key_press_event', self.onclick)
        self.pause=False
        Path("temp_fig/").mkdir(parents=True, exist_ok=True)




    def onclick(self,event):
        if(event.key == "enter"):
            self.pause=not pause
            print("paused" if pause else "resumed")

    def print_input_vs_output(self, input, output, groundtruth, savefig=default_savefig):
        cmap = cmr.get_sub_cmap('viridis', 0.6, 0.99)
        offset=0
        plt.clf()
        for l in range(4):
            for m in range(5):
                    actualax=plt.subplot(4, 5, m+1+l*5)
                    plt.axis("off")
                    plt.imshow(self.navigation_map*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - self.navigation_map, zorder=10)
                    plt.imshow(self.ex, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha=self.navigation_map)

                    if l==0: #plot input model
                        if m==0:
                            plt.imshow(input[0], vmin=0, vmax=1, cmap=cmap,alpha = input[0],zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(input[2], vmin=0, vmax=1, cmap=cmap,alpha = input[2],zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(input[4], vmin=0, vmax=1, cmap=cmap,alpha = input[4],zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(input[6], vmin=0, vmax=1, cmap=cmap,alpha = input[6],zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(input[8], vmin=0, vmax=1, cmap=cmap,alpha = input[8],zorder=2)
                            actualax.title.set_text('t²⁰')

                    elif l==1:# plot input path
                        if m==0:
                            plt.imshow(input[1], vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(input[3], vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(input[5], vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(input[7], vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(input[9], vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t²⁰')
                    elif l==2: #plot groundtruth
                        if m==0:
                            plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-25],zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(groundtruth[-20], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-20],zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(groundtruth[-15], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-15],zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(groundtruth[-10], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-10],zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(groundtruth[-5], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-5],zorder=2)
                            actualax.title.set_text('t²⁰')
                    else: #plot predicted map
                        if m==0:
                            plt.imshow(output[0]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[0]*self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(output[1]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[1]*self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(output[2]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[2]*self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(output[3]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[3]*self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(output[4]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[4]*self.navigation_map,zorder=2)
                            actualax.title.set_text('t²⁰')
        if savefig:
            self.savefig(f"temp_fig/paper_input_output{self.print_number}")
            self.print_number+=1
        else:
            self.fig.canvas.draw()
            plt.pause(0.1)

    def print_output_error(self, input, output, groundtruth, savefig=default_savefig, verbose =False):
        cmap = cmr.get_sub_cmap('viridis', 0.6, 0.99)
        offset=0
        plt.clf()
        for l in range(4):
            for m in range(5):
                    actualax=plt.subplot(4, 5, m+1+l*5)
                    plt.axis("off")
                    plt.imshow(self.navigation_map*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - self.navigation_map, zorder=10)
                    plt.imshow(self.ex, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha=self.navigation_map)
                    if l==0:
                        if m==0:
                            plt.imshow(input[0], vmin=0, vmax=1, cmap=cmap,alpha = input[0],zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(input[2], vmin=0, vmax=1, cmap=cmap,alpha = input[2],zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(input[4], vmin=0, vmax=1, cmap=cmap,alpha = input[4],zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(input[6], vmin=0, vmax=1, cmap=cmap,alpha = input[6],zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(input[8], vmin=0, vmax=1, cmap=cmap,alpha = input[8],zorder=2)
                            actualax.title.set_text('t²⁰')
                    elif l==1:
                        if m==0:
                            plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-25],zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(groundtruth[-20], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-20],zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(groundtruth[-15], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-15],zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(groundtruth[-10], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-10],zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(groundtruth[-5], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-5],zorder=2)
                            actualax.title.set_text('t²⁰')
                    elif l==2:
                        if m==0:
                            plt.imshow(output[0]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[0],zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(output[1]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[1],zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(output[2]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[2],zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(output[3]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[3],zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(output[4]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[4],zorder=2)
                            actualax.title.set_text('t²⁰')
                    else:
                        if m==0:
                            plt.imshow(abs(output[0]-groundtruth[-25]), vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁰')
                        if m==1:
                            plt.imshow(abs(output[1]-groundtruth[-20]), vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t⁵')
                        if m==2:
                            plt.imshow(abs(output[2]-groundtruth[-15]), vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁰')
                        if m==3:
                            plt.imshow(abs(output[3]-groundtruth[-10]), vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t¹⁵')
                        if m==4:
                            plt.imshow(abs(output[4]-groundtruth[-5]), vmin=0, vmax=1, cmap="gray",alpha = self.navigation_map,zorder=2)
                            actualax.title.set_text('t²⁰')
        if savefig:
            self.savefig(f"temp_fig/paper_output_error{self.print_number}")
            self.print_number+=1
        else:
            self.fig.canvas.draw()
            plt.pause(0.1)

    def print_evolution(self, input, output, groundtruth, position, savefig=default_savefig, verbose=False, destfolder="temp_fig"):
        cmap = cmr.get_sub_cmap('viridis', 0.6, 0.99)
        offset=0
        plt.clf()
        for l in range(3):
            for m in range(5):
                if not (l== 0 and m>=3 ):
                    actualax=plt.subplot(3, 5, m+1+l*5)
                    plt.axis("off")
                    plt.imshow(self.navigation_map*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - self.navigation_map, zorder=10)
                    plt.imshow(self.ex, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                    if l==0:
                        if m==0:
                            plt.imshow(input[8], vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                            actualax.title.set_text('Input (Model)')
                        if m==1:
                            plt.imshow(input[9], vmin=0, vmax=1, cmap='gray', zorder=3, alpha = self.navigation_map)
                            # plt.imshow(env.fleet.idleness_map, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2)
                            actualax.title.set_text('Input (Visit mask)')
                        if m==2:
                            plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                            plt.scatter(*position, zorder= 3, c="red", s=10)
                            plt.legend(["agents"])
                            actualax.title.set_text('Real time')
                    elif l==1:
                        if m==0:
                            plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-25],zorder=2)
                            actualax.title.set_text('Real t0')
                        if m==1:
                            plt.imshow(groundtruth[-20], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-20],zorder=2)
                            actualax.title.set_text('Real t5')
                        if m==2:
                            plt.imshow(groundtruth[-15], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-15],zorder=2)
                            actualax.title.set_text('Real t10')
                        if m==3:
                            plt.imshow(groundtruth[-10], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-10],zorder=2)
                            actualax.title.set_text('Real t15')
                        if m==4:
                            plt.imshow(groundtruth[-5], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-5],zorder=2)
                            actualax.title.set_text('Real t20')
                    else:
                        if m==0:
                            plt.imshow(output[0]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[0]*self.navigation_map,zorder=2)
                            actualax.title.set_text('Predicted t0')
                        if m==1:
                            plt.imshow(output[1]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[1]*self.navigation_map,zorder=2)
                            actualax.title.set_text('Predicted t5')
                        if m==2:
                            plt.imshow(output[2]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[2]*self.navigation_map,zorder=2)
                            actualax.title.set_text('Predicted t10')
                        if m==3:
                            plt.imshow(output[3]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[3]*self.navigation_map,zorder=2)
                            actualax.title.set_text('Predicted t15')
                        if m==4:
                            plt.imshow(output[4]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[4]*self.navigation_map,zorder=2)
                            actualax.title.set_text('Predicted t20')
                else:
                    actualax=plt.subplot(3, 5, m+1+l*5)
                    test_losses=[]
                    normal_losses=[]
                    gt_vector=[groundtruth[-25],groundtruth[-20],groundtruth[-15],groundtruth[-10],groundtruth[-5]]
                    for j in range(5):
                        test_loss = ((output[j][self.navigation_map == 1] - gt_vector[j][self.navigation_map == 1])**2).mean()
                        normal_loss= ((input[8][self.navigation_map == 1] - gt_vector[j][self.navigation_map == 1])**2).mean()
                        test_losses.append(test_loss)
                        normal_losses.append(normal_loss)
                    plt.bar(range(5), test_losses, 0.25, label="VAE")
                    plt.bar(np.asarray(range(5))+0.25, normal_losses, 0.25, label="Static")
                    if m==3:
                        actualax.set_ylim(0, max(test_losses))
                    else:
                        actualax.set_ylim(0, max(normal_losses))
                    actualax.set_title('Error (MSE)')
                    actualax.set_xticks(np.arange(5), labels=["t0","t5","t10","t15","t20"])
                    actualax.legend(loc='upper left')
        if savefig:
            plt.tight_layout()
            self.savefig(f"{destfolder}/paper_evolution{self.print_number}")
            self.print_number+=1
        else:
            self.fig.canvas.draw()
            plt.pause(0.001)

        if verbose:
            print(f"ERROR: {test_losses[0]} vs {normal_losses[0]}")


    def print_evolution_variance(self, input, output, groundtruth, position, output_var, savefig=default_savefig, verbose=False):
        cmap = cmr.get_sub_cmap('viridis', 0.6, 0.99)
        offset=0
        plt.clf()
        for l in range(3):
            for m in range(5):
                actualax=plt.subplot(3, 5, m+1+l*5)
                plt.axis("off")
                plt.imshow(self.navigation_map*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - self.navigation_map, zorder=10)
                plt.imshow(self.ex, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                if l== 0:
                    if m==0:
                        plt.imshow(input[8], vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                        actualax.title.set_text('Input (Model)')
                    if m==1:
                        plt.imshow(input[9], vmin=0, vmax=1, cmap='gray', zorder=3, alpha = self.navigation_map)
                        # plt.imshow(env.fleet.idleness_map, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2)
                        actualax.title.set_text('Input (Visit mask)')
                    if m==2:
                        plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
                        plt.scatter(*position, zorder= 3, c="red", s=10)
                        plt.legend(["agents"])
                        actualax.title.set_text('Real time')
                    if m==3:
                        plt.imshow(abs(output[4] - groundtruth[-5]), vmin=0, vmax=1, cmap='gray', zorder=3, alpha = self.navigation_map)
                        actualax.title.set_text('t20 error')
                    if m==4:
                        plt.imshow(output_var[4],  cmap='gray', zorder=3, alpha = self.navigation_map)
                        actualax.title.set_text('covariance')
                    
                elif l==1:
                    if m==0:
                        plt.imshow(groundtruth[-25], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-25],zorder=2)
                        actualax.title.set_text('Real t0')
                    if m==1:
                        plt.imshow(groundtruth[-20], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-20],zorder=2)
                        actualax.title.set_text('Real t5')
                    if m==2:
                        plt.imshow(groundtruth[-15], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-15],zorder=2)
                        actualax.title.set_text('Real t10')
                    if m==3:
                        plt.imshow(groundtruth[-10], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-10],zorder=2)
                        actualax.title.set_text('Real t15')
                    if m==4:
                        plt.imshow(groundtruth[-5], vmin=0, vmax=1, cmap=cmap,alpha = groundtruth[-5],zorder=2)
                        actualax.title.set_text('Real t20')
                else:
                    if m==0:
                        plt.imshow(output[0]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[0],zorder=2)
                        actualax.title.set_text('Predicted t0')
                    if m==1:
                        plt.imshow(output[1]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[1],zorder=2)
                        actualax.title.set_text('Predicted t5')
                    if m==2:
                        plt.imshow(output[2]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[2],zorder=2)
                        actualax.title.set_text('Predicted t10')
                    if m==3:
                        plt.imshow(output[3]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[3],zorder=2)
                        actualax.title.set_text('Predicted t15')
                    if m==4:
                        plt.imshow(output[4]+offset, vmin=0, vmax=1, cmap=cmap,alpha = output[4],zorder=2)
                        actualax.title.set_text('Predicted t20')
        if savefig:
            plt.tight_layout()
            self.savefig(f"temp_fig/paper_evolution_cov{self.print_number}")
            self.print_number+=1
        else:
            self.fig.canvas.draw()
            plt.pause(0.001)

        if verbose:
            pass

    def print_separated(self, data, name, savefig=default_savefig, verbose=False, cmap = 'viridis', increment=True):
        plt.clf()
        plt.imshow(self.navigation_map*np.NaN, vmin=0, vmax=1, cmap = 'copper_r', alpha = 1 - self.navigation_map, zorder=10)
        if cmap=='viridis':
            plt.imshow(self.ex, vmin=0, vmax=1, cmap = cmr.get_sub_cmap('viridis', 0.30, 0.99), zorder=2, alpha = self.navigation_map)
        plt.axis("off")

        for i in range(len(data)):
            if cmap=='viridis':
                plt.imshow(data[i], vmin=0, vmax=1, cmap=cmr.get_sub_cmap('viridis', 0.60, 0.99), aspect='auto', alpha=data[i],zorder=3)
            else:
                plt.imshow(data[i], vmin=0, vmax=1, cmap='gray', aspect='auto',alpha= self.navigation_map,zorder=3)
    
            if savefig:
                plt.tight_layout()
                self.savefig(f"temp_fig/{name}_{self.print_number}")
                if increment:
                    self.print_number+=1
            else:
                self.fig.canvas.draw()
                plt.pause(0.001)

    def print_colorbars(self, savefig=default_savefig):
        fig, ax = plt.subplots(figsize=(2, 18), layout='constrained')
        cmap = cmr.get_sub_cmap('viridis', 0.60, 0.99)  # define the colormap
        # extract all colors from the .jet map
        cmaplist = [cmap(i) for i in range(cmap.N)]
        # force the first color entry to be cmap 0.3

        cmap2 = cmr.get_sub_cmap('viridis', 0.30, 0.99)  # define the colormap

        cmaplist[0] = np.asarray([0.2,0.4156, 0.5411, 1])
        
        cmap2 = mpl.colors.LinearSegmentedColormap.from_list(
            'Custom cmap', cmaplist, cmap.N)

        # define the bins and normalize
        bounds = np.linspace(0, 5, 7)
        bounds2 = np.linspace(0, 25, 26)
        norm = mpl.colors.BoundaryNorm(bounds, cmap2.N)
        norm2 = mpl.colors.BoundaryNorm(bounds2, cmap2.N)

        cb = mpl.colorbar.ColorbarBase(ax, cmap=cmap2, norm=norm2,
            spacing='proportional', ticks=bounds2, boundaries=bounds2, format='%1i')
        


        # cb.set_ticklabels(["0.0","1.0","2.0","3.0","4.0","5.0", ""])
        labels=[""]*26
        labels[0]="0"
        labels[5]="0.2"
        labels[10]="0.4"
        labels[15]="0.6"
        labels[20]="0.8"
        labels[25]="1"
        cb.set_ticklabels(labels)
        cb.outline.set_visible(False)
        plt.yticks(fontsize=50)

        plt.savefig(f"colorbar2.pdf")


        ############################################################################################################
        #### Small Colorbar
        ############################################################################################################
        plt.clf()
        fig, ax = plt.subplots(figsize=(2, 18), layout='constrained')
        cb = mpl.colorbar.ColorbarBase(ax, cmap=cmap2, norm=norm,
        spacing='proportional', ticks=bounds, boundaries=bounds, format='%1i')
        cb.set_ticklabels(["0.0","1.0","2.0","3.0","4.0","5.0", ""])
        cb.outline.set_visible(False)
        plt.yticks(fontsize=50)
        plt.savefig(f"colorbar.pdf")



        ############################################################################################################
        #create custom colormap
        ############################################################################################################

        plt.clf()
        fig, ax = plt.subplots(figsize=(2, 18), layout='constrained')

        colorlist= cmap2(np.linspace(0, 1, 26))

        colorlist=np.insert(colorlist, 4, [0.2,0.4156, 0.5411, 1]).reshape(27,4)

        print(colorlist)

        new_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap2.name, a=0, b=1),
        colorlist)

        bounds3 = np.linspace(0, 1, 27)
        cb = mpl.colorbar.ColorbarBase(ax, cmap=new_cmap, norm= mpl.colors.BoundaryNorm(bounds3, new_cmap.N),
                                       spacing='proportional', ticks=bounds3, boundaries=bounds3, format='%1i')
        labels=[""]*27
        labels[0]="-1"
        labels[1]="0"
        labels[6]="0.2"
        labels[11]="0.4"
        labels[16]="0.6"
        labels[21]="0.8"
        labels[26]="1"
        cb.set_ticklabels(labels)
        cb.outline.set_visible(False)
        plt.yticks(fontsize=50)
        plt.savefig(f"colorbar3.pdf")




        
        ############################################################################################################
        ####Gray Colorbar
        ############################################################################################################
        plt.clf()
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        m=mpl.cm.ScalarMappable(norm=norm, cmap="gray")
        fig, ax = plt.subplots(figsize=(2, 18), layout='constrained')
        aux = plt.colorbar(m, cax=ax, orientation='vertical')
        aux.outline.set_visible(False)
        plt.yticks(fontsize=50)
        plt.savefig(f"colorbargray.pdf")
        
    def savefig(self, filename, filetype=default_filetype):
        if "pdf" in filetype:
            self.fig.savefig(filename + ".pdf")
        else:
            self.fig.savefig(filename + filetype, bbox_inches='tight', pad_inches=0, dpi=200, transparent=True)
        

if __name__ == "__main__":
    plotter= Plotter()
    # plotter.print_colorbars()
    to_gif()
