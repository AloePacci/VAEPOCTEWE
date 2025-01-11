import numpy as np
import pandas as pd 
from tqdm import trange
import matplotlib.pyplot as plt


class GreedyAgent:

	def __init__(self, world: np.ndarray, movement_length: float, seed = 0, influence_radius=2, alpha=10, beta=50, gamma=0):
		
		self.world = world
		self.move_length = movement_length
		self.t = 0
		self.alpha=alpha #for exploring
		self.beta=beta #for following trash
		self.gamma=gamma #proximity to ships
		self.rng_generator=np.random.default_rng(seed=seed)
		self.actions = np.round(np.array([[np.cos(2*np.pi*i/8), np.sin(2*np.pi*i/8)] for i in range(8)])).astype(int)
		self.influence_radius=influence_radius
	
	def move(self, actual_position, infered_map, influence_map, vehicles):
		rewards = self.get_actions_reward(actual_position,infered_map,influence_map,vehicles)
		ordered_rewards= list(np.sort(rewards))
		while len(ordered_rewards)>0:
			best_reward=ordered_rewards.pop()
			if np.isnan(best_reward):
				continue
			action=rewards.index(best_reward)
			if not self.check_collision(action, actual_position):
				break
		self.t += 1

		return action
	
	def check_collision(self, action, actual_position):
		""" Check if the agent collides with an obstacle """
		new_position = np.asarray(actual_position) + np.asarray(self.actions[action])* self.move_length
		new_position = np.ceil(new_position).astype(int)
		OBS = (new_position[0] < 0) or (new_position[0] >= self.world.shape[0]-1) or (new_position[1] < 0) or (new_position[1] >= self.world.shape[1]-1)
		if not OBS:
			OBS = self.world[new_position[0], new_position[1]] == 0
		return OBS

	def get_actions_reward(self, actual_position, infered_map, influence_map,vehicles):
		rewards=[]
		infered_map = (np.asarray(infered_map))*self.beta
		infered_map = np.where(infered_map != 0, infered_map, infered_map+1/5*self.beta)
		for action in range(len(self.actions)):
			reward=0
			hidden_pos=actual_position+self.actions[action]*self.move_length

			for i in range(self.influence_radius):
				for j in range(self.influence_radius):
					new_position=[hidden_pos[0]-self.influence_radius//2+j, hidden_pos[1]-self.influence_radius//2+i]
					try:
						OBS = (new_position[0] < 0) or (new_position[0] >= self.world.shape[0]-1) or (new_position[1] < 0) or (new_position[1] >= self.world.shape[1]-1)
						if not OBS:
							OBS = self.world[new_position[0], new_position[1]] == 0
						if not OBS:
							reward+=self.alpha*(infered_map[-1][hidden_pos[0]-self.influence_radius//2+j][hidden_pos[1]-self.influence_radius//2+i]**2)*((1-influence_map[hidden_pos[0]-self.influence_radius//2+j][hidden_pos[1]-self.influence_radius//2+i])+0.1)	
					except:
						pass
			if reward == 0:
				reward-=100 #TODO: vehicle has wrong rewards
			
			for i in vehicles:
				try:
					if (actual_position[0] == i.position[0] and actual_position[1] == i.position[1]):
						continue
					if np.linalg.norm(hidden_pos - i.position)<self.influence_radius: #avoid crashing
						reward-=100000**2
						continue
					#relative proximity
					original_distance=np.linalg.norm(actual_position-i.position)
					new_distance=np.linalg.norm(hidden_pos-i.position)
					if new_distance == 0:
						continue
					reward-=(original_distance/new_distance)*self.gamma #so that, if we get further, penalization is lower #TODO: Wonder to make it exponential
				except:
					pass
			if self.check_collision(action, actual_position):
				reward-=1000000
			rewards.append(reward)
		return rewards
