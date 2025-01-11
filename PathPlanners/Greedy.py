import numpy as np
import pandas as pd 
from tqdm import trange
import matplotlib.pyplot as plt


class GreedyAgent:

	def __init__(self, world: np.ndarray, movement_length: int, seed = 0):
		
		self.world = world
		self.move_length = movement_length
		self.t = 0
		self.rng_generator=np.random.default_rng(seed=seed)
		self.actions = np.round(np.array([[np.cos(2*np.pi*i/8), np.sin(2*np.pi*i/8)] for i in range(8)])).astype(int)
	
	def move(self, actual_position, time_dependence, vehicles):
		rewards = self.get_actions_reward(actual_position, time_dependence, vehicles)
		ordered_rewards= list(np.sort(rewards))
		best_reward=ordered_rewards.pop()
		action=rewards.index(best_reward) #check action is valid
		self.t += 1

		return action
	
	def get_actions_reward(self, actual_position, time_dependence ,vehicles):
		rewards=[]
		for action in range(len(self.actions)):
			reward=0
			visited=[]
			for j in range(1, self.move_length+1):
				visited.append(actual_position+self.actions[action]*j)
			#check collision
			OBS = False
			for pos in visited:
				OBS |= (pos[0] < 0) or (pos[0] >= self.world.shape[0]-1) or (pos[1] < 0) or (pos[1] >= self.world.shape[1]-1)
				OBS |= self.world[pos[0], pos[1]] == 0
				for i in vehicles:
					if (pos[0] == i[0][0] and pos[1] == i[0][1]):
						OBS |= True
			if OBS:
				reward=-1 #select bad reward, TODO: there must be a possible position
			else:
				for pos in visited:
					reward+=1-time_dependence[pos[0]][pos[1]]
			rewards.append(reward)
		return rewards
