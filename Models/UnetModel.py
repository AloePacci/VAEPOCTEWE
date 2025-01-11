import sys,os

import torch
import torch as th
import numpy as np
from Models.unet import UNet, VAEUnet
from Models.MiopicModel import MiopicModel


benchmark_2_vae_path = {'algae_bloom': r'runs/optuna/algae_bloom/VAEUnet_algae_bloom_test_trial_num_12.pth',
                        'shekel':      r'runs/optuna/shekel/VAEUnet_shekel_test_trial_num_18.pth',
						'cpp_sim': 	   r'runs/optuna/cpp_sim/DynVAEUnet_cppSim_test_trial_num_1.pth',}


class UnetDeepModel:

	def __init__(self, navigation_map: np.ndarray,
	             model_path: str,
	             device: str = 'cuda:0',
	             resolution=1,
	             influence_radius=2, dt=0.7):
		
		self.navigation_map = navigation_map
		self.device = th.device('cuda:0' if th.cuda.is_available() else 'cpu')

		# Create the miopic predictor
		self.pre_model = MiopicModel(navigation_map, influence_radius, resolution, dt)
		# Create the model
		self.model = UNet(n_channels_in=2, n_channels_out=1, bilinear=False, scale=2).to(device)
		# Import the model
		self.model.load_state_dict(th.load(model_path))
		self.model.eval()

		self.model_map = np.zeros_like(self.navigation_map)

	def update(self, x: np.ndarray, y: np.ndarray, t: np.ndarray = None):
		# Update the miopic model
		self.pre_model.update(x, y)

		# Use the miopic model to predict the map
		pre_model_map = self.pre_model.predict()

		with th.no_grad():
			# Feed the model
			input_tensor_0 = th.from_numpy(t).unsqueeze(0).unsqueeze(0).to(self.device).float()
			input_tensor_1 = th.from_numpy(pre_model_map).unsqueeze(0).unsqueeze(0).to(self.device).float()
			# Stack using the dim 1
			input_tensor = th.cat((input_tensor_0, input_tensor_1), dim=1)
			# Predict the model #
			output_tensor = self.model(input_tensor)
			# Get the numpy array
			model_map = output_tensor.squeeze(0).squeeze(0).cpu().detach().numpy() * self.navigation_map
			model_map[self.pre_model.X[:, 0], self.pre_model.X[:, 1]] = self.pre_model.Y
			self.model_map = model_map

	def predict(self):
		return self.model_map

	def reset(self):
		self.model_map = np.zeros_like(self.navigation_map)
		self.pre_model.reset()


class VAEUnetDeepModel(UnetDeepModel):
	""" Subclass of UnetDeepModel that uses a VAEUnet model """

	def __init__(self, navigation_map: np.ndarray, model_path: str, device: str = 'cuda:0', resolution=1,
	             influence_radius=2, dt=0.7, N_imagined=1):

		self.navigation_map = navigation_map
		self.device = th.device(device if th.cuda.is_available() else 'cpu')

		# Create the miopic predictor
		self.pre_model = MiopicModel(navigation_map, influence_radius, resolution, dt)
		# Create the models
		self.model = VAEUnet(input_shape=navigation_map.shape, n_channels_in=2, n_channels_out=1, bilinear=False, scale=2).to(device)
	
		
		self.model.eval()
		# Import the model
		self.model.load_state_dict(th.load(model_path, map_location=device))
		self.model.eval()

		self.model_map = np.zeros_like(self.navigation_map)

		self.N_imagined = N_imagined

	def update(self, x: np.ndarray, y: np.ndarray, t: np.ndarray = None):

		# Update the miopic model
		self.pre_model.update(x, y)

		# Use the miopic model to predict the map
		pre_model_map = self.pre_model.predict()

		with th.no_grad():

			# Feed the model
			input_tensor_0 = th.from_numpy(t).unsqueeze(0).unsqueeze(0).to(self.device).float()
			input_tensor_1 = th.from_numpy(pre_model_map).unsqueeze(0).unsqueeze(0).to(self.device).float()
			# Stack using the dim 1
			input_tensor = th.cat((input_tensor_0, input_tensor_1), dim=1)
			# Predict the model #
			if self.N_imagined == 1:
				output_tensor = self.model.forward_with_prior(input_tensor)
			else:
				output_tensor = self.model.imagine(N=self.N_imagined, x=input_tensor)

			# Get the numpy array

			self.model_map = output_tensor.squeeze(0).squeeze(0).cpu().detach().numpy() * self.navigation_map


class VAEUnetDeepModelDyn():
	""" Subclass of UnetDeepModel that uses a VAEUnet model with a window for prediction """

	def __init__(self, navigation_map: np.ndarray, model_path: str, device: str = 'cuda:0', resolution=1,
	             influence_radius=2, N_imagined=1, map_memory = 5, prediction_step=1):
		self.processed=False
		self.navigation_map = navigation_map
		self.device = th.device(device if th.cuda.is_available() else 'cpu')
		self.map_memory=map_memory
		# Create the miopic predictor
		self.pre_model = MiopicModel(navigation_map, 0, resolution)
		# Create the models
		self.model = VAEUnet(input_shape=navigation_map.shape, n_channels_in=map_memory*2 , n_channels_out=map_memory, bilinear=False, scale=2).to(device)
		self.actions_memory=[]
		self.pred_map_memory=[]
		self.gt_memory =[]
		self.error_mask = th.Tensor(navigation_map).to(device)
		self.prediction_step = prediction_step
		self.feed_counter = 0
		
		self.model.eval()
		# Import the model
		if os.path.exists(model_path):
			self.model.load_state_dict(th.load(model_path, map_location=device))
			self.model.eval()
			print("Loaded previous trained model")
		# else:
		# 	# print("No previous trained model. Creating a new one")
		self.model_map = np.zeros_like(self.navigation_map)

		self.N_imagined = N_imagined

	def update(self):
		if len(self.pred_map_memory) <self.map_memory:
			print("Skipping update, not ready, did you remember to feed the model?")
			return
		
		with th.no_grad():
			# Feed the model
			input_tensor_=[] #aux for transform
			for tensor in (self.pred_map_memory[-5:]+self.actions_memory[-5:]):
				input_tensor_.append(th.from_numpy(tensor).unsqueeze(0).unsqueeze(0).to(self.device).float())
			# Stack using the dim 1
			input_tensor = th.cat(input_tensor_, dim=1)
			# Predict the model #
			if self.N_imagined == 1:
				output_tensor = self.model.forward_with_prior(input_tensor)
			else:
				output_tensor = self.model.imagine(N=self.N_imagined, x=input_tensor)

			# Get the numpy arrays
			self.model_map = output_tensor.squeeze(0).squeeze(0).cpu().detach().numpy() * self.navigation_map
			self.processed=True

	def train(self):
		if len(self.gt_memory)<self.map_memory or len(self.pred_map_memory)!=self.map_memory*2:
			print("Skipping training, not ready, did you remember to feed the model?")
			return
		
		with th.no_grad():
			# Feed the model
			input_tensor_=[] #aux for transform
			gt_tensor_=[]
			for tensor in (self.pred_map_memory[:-5]+self.actions_memory [:-5]): #we get first 2
				input_tensor_.append(th.from_numpy(tensor).unsqueeze(0).unsqueeze(0).to(self.device).float())
			for tensor in self.gt_memory[-5:]:
				gt_tensor_.append(th.from_numpy(tensor).unsqueeze(0).unsqueeze(0).to(self.device).float())
			# Stack using the dim 1
			input_tensor = th.cat(input_tensor_, dim=1)
			gt_tensor=th.cat(gt_tensor_, dim=1)
			# Predict the model #
		# Forward pass
		self.last_gt=gt_tensor
		return self.model(input_tensor, gt_tensor)

	def predict(self, idx=-1):
		if not self.processed:
			# print(f"Not ready {self.model_map.shape}")
			return self.model_map
		# print(f"ready {self.model_map.shape[idx]}")
		return self.model_map[idx]
	
	def feed(self, x: np.ndarray, y: np.ndarray, t: np.ndarray, gt : np.ndarray = None):
		# Update the miopic model
		self.pre_model.update(x, y)

		# Use the miopic model to predict the map
		pre_model_map = self.pre_model.predict()

		if self.feed_counter % self.prediction_step == 0:
			self.feed_counter +=1

			#update memory to memory_map channels
			self.pred_map_memory.append(pre_model_map.copy())
			self.actions_memory.append(t.copy())
			if gt is not None:
				self.gt_memory.append(gt.copy())

			if len(self.pred_map_memory)<=self.map_memory*2: #we need 2 times the data, one to feed, other for error
				return
			self.pred_map_memory.pop(0) #we discard an empty map
			self.actions_memory.pop(0)
			if gt is not None:
				self.gt_memory.pop(0)
		else:
			self.feed_counter +=1

	def reset(self):
		self.model_map = np.zeros_like(self.navigation_map)
		self.pre_model.reset()
		self.processed=False

	def draw(self):
		from torchview import draw_graph
		size=(10, 62, 46)
		model_graph = draw_graph(self.model, input_size=size, device='cuda:0', save_graph=True, filename="Autoencoder")
		model_graph.visual_graph