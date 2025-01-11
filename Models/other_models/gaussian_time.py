import math
import torch
import gpytorch
from matplotlib import pyplot as plt
import sys
sys.path.append("../../")
from ModelTrain.dataset import DynamicDataset
from torch.utils.data import DataLoader

train_traj_file_name = ['../../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak.npy',
                        "../../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak_disp.npy",
                        "../../../Datasets/dataset_cpp_sim_posttest_greedy_mem5_iter5_defuniak_triangular.npy",
                        ]

print("loading dataset")
# Create the dataset
dataset = DynamicDataset(path_list = train_traj_file_name, 
                        prediction_step = 5,
                        transform=None, limit=100)
print("loading datatest")
device = torch.device("cpu") if not torch.cuda.is_available() else torch.device("cuda:0")

print(f"Shape of the dataset: {dataset.trajectories.shape} , test: {dataset.gts.shape}")

input_=torch.Tensor(dataset.trajectories[0,0,:93,:93]).float().to(device)
output_=torch.Tensor(dataset.gts[0,0,:93,:93]).float().to(device)
# We will use the simplest form of GP model, exact inference
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=input_.shape)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(batch_shape=input_.shape),
            batch_shape=input_.shape
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# initialize likelihood and model
print([input_.shape, dataset.gts[0][0].shape])

likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=input_.shape)
model = ExactGPModel(input_, output_, likelihood).to(device)


# this is for running the notebook in our testing framework
import os
smoke_test = ('CI' in os.environ)
training_iter = 2 if smoke_test else 50


# Find optimal model hyperparameters
model.train()
likelihood.train()

# Use the adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  # Includes GaussianLikelihood parameters

# "Loss" for GPs - the marginal log likelihood
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

for j in range(1,len(dataset)):
    for i in range(training_iter):
        input_=torch.Tensor(dataset.trajectories[j,0,:93,:93]).float().to(device)
        output_=torch.Tensor(dataset.gts[j,0,:93,:93]).float().to(device)
        # Zero gradients from previous iteration
        optimizer.zero_grad()
        # Output from model
        output = model(input_)
        # Calc loss and backprop gradients
        loss = -mll(output, output_).sum()
        loss.backward()
        print('Iter %d/%d - Loss: %.3f' % (i + 1, training_iter, loss.item()))
        optimizer.step()