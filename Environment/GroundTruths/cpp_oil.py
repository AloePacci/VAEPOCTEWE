from torch.utils.data import Dataset
import sys
import torch
import time
import colorcet as cc
import numpy as np
sys.path.append(".")
from .SIMULATOR import SIMULATOR

class cpp_simulator():
    def __init__(self, memory_steps=10, map_interstep=1, map_name="acoruna_port" , map_path="../mapas/", seed=-1, load=False, transform=None, number_of_sources=1, triangular=False, dt_sim= 0.3, kw_sim = 1, kc_sim = 1, flow_sim = 1, gamma_sim = 0.3):
        self.mapa=f"{map_path}{map_name}.csv"
        self.map_interstep=map_interstep
        self.number_of_sources=number_of_sources
        self.memory_steps=memory_steps
        self.map = np.genfromtxt(self.mapa, delimiter=" ")
        self.fig=None
        self.visitable_positions = np.column_stack(np.where(self.map == 1)).astype(int)
        self._contamination_positions=[]
        self.seed = seed
        self.dt_sim = dt_sim
        self.kw_sim = kw_sim
        self.kc_sim = kc_sim
        self.flow_sim = flow_sim
        self.gamma_sim = gamma_sim
        self.triangular = triangular
        self.map_simulation_depth = 0 #add one more as last data needs next for prediction 
        self.cpp_simulator=SIMULATOR(_filepath=self.mapa, _dt=self.dt_sim, _kw=self.kw_sim, _kc=self.kc_sim, _gamma=self.gamma_sim, _flow=self.flow_sim, _number_of_sources=self.number_of_sources, _max_contamination_value=5, _source_fuel=100000, _random_seed=self.seed, _triangular=self.triangular)

    def step(self):
        for i in range(self.map_interstep):
            self.cpp_simulator.step()

    def reset(self, seed = -1):
        if seed != -1: #if specified new seed, change seed
            self.seed = seed
        self.cpp_simulator=SIMULATOR(_filepath=self.mapa, _dt=self.dt_sim, _kw=self.kw_sim, _kc=self.kc_sim, _gamma=self.gamma_sim, _flow=self.flow_sim, _number_of_sources=self.number_of_sources, _max_contamination_value=5, _source_fuel=100000, _random_seed=self.seed, _triangular=self.triangular)
        self.cpp_simulator.reset(_seed = self.seed)

    def get_density(self, apply_gaussian = True):
        aux=self.cpp_simulator.get_normalized_density(apply_gaussian)
    
    def read(self, position = None):
        if position is None:
            return self.cpp_simulator.get_normalized_density()
        else:
            return self.cpp_simulator.get_normalized_density()[position[:,0].astype(int), position[:,1].astype(int)]
    
    def update_to_time(self, t):
        """ Update the environment a number of steps """
        raise NotImplementedError('This method has not being implemented yet.')

    def render(self):
        if self.fig==None:
            import matplotlib.pyplot as plt
            self.fig, self.ax = plt.subplots(1, 2, figsize=(10, 5))
            cid = self.fig.canvas.mpl_connect('key_press_event', self.onclick)
            print("press enter to Pause/resume the simulation")
            self.u=self.simulator.u.tolist()
            self.v=self.simulator.v.tolist()
            for i in range(len(self.map.map)):
                for j in range(len(self.map.map[0])):
                    if self.map.map[i][j]==0:
                        self.v[j][i]=0
                        self.u[j][i]=0
            rendered = np.copy(self.map.map) * self.simulator.density
            rendered[self.map.map == 0] = np.nan
            self.im1 = self.ax[1].imshow(rendered, interpolation='nearest', cmap='jet', vmin=0, vmax=30)
            self.source_p = self.ax[1].scatter(self.simulator.source_points[1], self.simulator.source_points[0], c='r', label='Source points')
            plt.legend()
        else:
            self.ax[0].clear()
            rendered = np.copy(self.map.map) * self.simulator.density
            rendered[self.map.map == 0] = np.nan
            self.im1.set_data(rendered)

        self.ax[0].quiver(self.simulator.y, self.simulator.x, self.v, self.u, scale=50)
        self.ax[0].set_xlim((0, self.map.map.shape[1]))
        self.ax[0].set_ylim((0, self.map.map.shape[0]))
        self.ax[0].scatter(self.simulator.contamination_position[1], self.simulator.contamination_position[0], s=20)
        self.ax[0].invert_yaxis()

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.5)
        while self.pause and plt.fignum_exists(1):
            plt.pause(0.001)