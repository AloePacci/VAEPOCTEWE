import numpy as np
import pandas as pd 
from tqdm import trange
import matplotlib.pyplot as plt


class WanderingAgent:

	def __init__(self, world: np.ndarray, movement_length: float, number_of_actions: int, consecutive_movements = None, seed = 0, allow_opposite = True):
		
		self.world = world
		self.move_length = movement_length
		self.number_of_actions = number_of_actions
		self.allow_opposite = allow_opposite
		self.consecutive_movements = consecutive_movements
		self.t = 0
		self.action = None
		self.rng_generator=np.random.default_rng(seed=seed)
	
	def move(self, actual_position, fleet):

		if self.action is None:
			self.action = self.select_action_without_collision(actual_position, fleet)
		
		# Compute if there is an obstacle or reached the border #
		OBS = self.check_collision(self.action, actual_position,fleet)

		if OBS:
			self.action = self.select_action_without_collision(actual_position,fleet)

		if self.consecutive_movements is not None:
			if self.t == self.consecutive_movements:
				self.action = self.select_action_without_collision(actual_position, fleet)
				self.t = 0

		self.t += 1
		return self.action
	
	
	def action_to_vector(self, action):
		""" Transform an action to a vector """

		vectors = np.array([[np.cos(2*np.pi*i/self.number_of_actions), np.sin(2*np.pi*i/self.number_of_actions)] for i in range(self.number_of_actions)])

		return np.round(vectors[action]).astype(int)
	
	def opposite_action(self, action):
		""" Compute the opposite action """
		return (action + self.number_of_actions//2) % self.number_of_actions
	
	def check_collision(self, action, actual_position, fleet):
		""" Check if the agent collides with an obstacle """
		new_position = actual_position + self.action_to_vector(action) * self.move_length
		new_position = np.ceil(new_position).astype(int)
		
		OBS = not (0 < new_position[0]<= self.world.shape[0]-1 and 0 < new_position[1] <=  self.world.shape[1]-1)
		if not OBS:
			for j in range(1, self.move_length+1):
				minipos = actual_position+self.action_to_vector(action)*j
				minipos = np.ceil(minipos).astype(int)
				OBS |= self.world[minipos[0], minipos[1]] == 0
			for i in fleet:
					if (new_position[0] == i[0][0] and new_position[1] == i[0][1]):
						OBS |= True
		return OBS

	def select_action_without_collision(self, actual_position, fleet):
		""" Select an action without collision """
		action_caused_collision = [self.check_collision(action, actual_position, fleet) for action in range(self.number_of_actions)]

		# Select a random action without collision and that is not the opposite previous action #
		if self.action is not None and not self.allow_opposite:
			opposite_action = self.opposite_action(self.action)
			action_caused_collision[opposite_action] = True
		action = self.rng_generator.choice(np.where(np.logical_not(action_caused_collision))[0])
		if action_caused_collision[action]:
			print(f"something weird happened with vehicle at {actual_position}")

		return action
	
