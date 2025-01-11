import sys
import optuna
from optuna.trial import TrialState
sys.path.append('.')
from Models.unet import VAEUnet
import torch as th
import torch.nn.functional as F
from ModelTrain.dataset import DynamicDataset
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.utils.tensorboard as tb
from pathlib import Path
from tqdm.auto import tqdm
import numpy as np
import time
import os
import argparse
import joblib


parser = argparse.ArgumentParser(description='Train a multiagent DQN agent to solve the patrolling problem.')
parser.add_argument('--benchmark', type=str, default='cpp_sim', choices=['cpp_sim'],
                    help='The benchmark to use.')
parser.add_argument('--mapname', type=str, default='acoruna_port', choices=['acoruna_port', 'alamillo', 'ypacarai_map', 'algeciras', 'defuniak'],
                    help='The map to use.')
parser.add_argument('--device', type=int, default=0, help='The device to use.', choices=[-1, 0, 1])
parser.add_argument('--timeout', type=int, default=2000)
parser.add_argument('--n_trials', type=int, default=50)
parser.add_argument('--scale', type=int, default=1) 
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--test_size', type=int, default=300)
parser.add_argument('--test_error', type=str, default='mse_kl_feat', choices=['mse', 'mse_kl_feat'], help='The error to measure in testing')
parser.add_argument('--train_error', type=str, default='mse_kl_feat', choices=['mse', 'mse_kl_feat'], help='The error to measure in testing')
parser.add_argument('--train_limit', type=int, default=0)
parser.add_argument('--test_limit', type=int, default=0)
parser.add_argument('--prediction_step', type=int, default=5)
# parser.add_argument('--learning_rate', type=float, default=12.32e-4, help='learning rate')
# parser.add_argument('--alpha', type=float, default=11.341)
# parser.add_argument('--beta', type=float, default=3.658)
# parser.add_argument('--gamma', type=float, default=1.031)
parser.add_argument('--learning_rate', type=float, default=4.172e-4, help='learning rate')
parser.add_argument('--alpha', type=float, default=5.118)
parser.add_argument('--beta', type=float, default=5.856)
parser.add_argument('--gamma', type=float, default=0.116)


# Compose a name for the experiment
args = parser.parse_args()

# train_traj_file_name = ['../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak.npy',
#                         "../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_disp.npy",
#                         "../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_triangular.npy",
#                         ]
# test_traj_file_name = ['../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak.npy',
#                        "../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_disp.npy",
#                        "../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_triangular.npy",
#                         ]

# train_traj_file_name = ['../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_influence4.npy',
#                         "../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_disp_influence4.npy",
#                         "../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_triangular_influence4.npy",
#                         ]
# test_traj_file_name = ['../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_influence4.npy',
#                        "../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_disp_influence4.npy",
#                        "../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_triangular_influence4.npy",
#                         ]

train_traj_file_name = ['../Datasets/dataset_cpp_sim_train_rrna_mem5_iter5_defuniak_triangular_influence4.npy']
test_traj_file_name = ['../Datasets/dataset_cpp_sim_test_rrna_mem5_iter5_defuniak_triangular_influence4.npy']
print("loading dataset")
# Create the dataset
dataset = DynamicDataset(path_list = train_traj_file_name, 
                        prediction_step = args.prediction_step,
                        transform=None, limit=args.train_limit)
print("loading datatest")

dataset_test = DynamicDataset(path_list = test_traj_file_name, 
                        prediction_step = args.prediction_step,
                        transform=None, limit=args.test_limit)

print(f"Shape of the dataset: {dataset.trajectories.shape} , test: {dataset_test.trajectories.shape}")

# Create the dataloader
dataloader = DataLoader(dataset, batch_size = args.batch_size, shuffle = True, num_workers = 0, )
dataloader_test = DataLoader(dataset_test, batch_size = args.batch_size, shuffle = True, num_workers = 0)

# Training Loop #
mask = np.genfromtxt(f'Environment/mapas/{args.mapname}.csv', delimiter=' ')
device = 'cpu' if args.device == -1 else f'cuda:{args.device}'
error_mask = th.Tensor(mask).to(device)
#extract map_memory from map
mapmemory = int(dataset.trajectories.shape[-3]/2)

def beta_scheduler(t, beta_min = 0.001, beta_max=1.0, t_beta_min=0.0, t_beta_max=0.2):

    if t < t_beta_min:
        return beta_min
    elif t_beta_min > t > t_beta_max:
        return beta_min + (beta_max - beta_min) * (t - t_beta_min) / (t_beta_max - t_beta_min)
    else:
        return beta_max

def train():
    model = VAEUnet(input_shape=dataset.trajectories.shape[2:], n_channels_in=mapmemory*2, n_channels_out=mapmemory, bilinear=False, scale = args.scale).to(device)
    # Define the optimizer
    optimizer = th.optim.Adam(model.parameters(), lr = args.learning_rate)
    # Define the number of epochs
    N_epochs = args.epochs
    #loss value
    min_loss = None
    # Remove the previous tensorboard log and create a new one with the current time
    dir_path = 'runs/TrainingUnet/VAEUnet_{}_{}'.format(args.benchmark, time.strftime("%Y%m%d-%H%M%S"))
    Path("runs/TrainingUnet/").mkdir(parents=True, exist_ok=True)
    os.system('rm -rf ' + dir_path)
    writer = tb.SummaryWriter(log_dir=dir_path, comment='VAEUnet_training_{}'.format(args.benchmark))
    for epoch in tqdm(range(N_epochs), desc="Epochs: "):
        model.train()
        for i, data in tqdm(enumerate(dataloader), desc="Batches: ", total= len(dataset) // args.batch_size + 1):
            # Get the batch
            batch, batch_gt = data
            
            # Transform the batch to a float Tensor for the model
            with th.no_grad():
                batch = th.Tensor(batch).float().to(device)
                batch_gt = th.Tensor(batch_gt).float().to(device)

            # Forward pass
            output, prior, posterior = model(batch, batch_gt)

            running_loss, running_loss_mse, running_loss_kl, running_loss_perceptual = model.compute_loss(x = batch, 
                                            x_true = batch_gt, 
                                            x_out = output, 
                                            prior = prior, 
                                            posterior = posterior, 
                                            beta = args.beta*beta_scheduler(epoch/N_epochs), 
                                            alpha=args.alpha,
                                            gamma=args.gamma,
                                            foresight_factor = 0.9,
                                            error_mask=error_mask)
            
            # Add the loss to the running loss
            acrunning_loss_mse = sum([mse_los.item() for mse_los in running_loss_mse])

            # Reset the gradients
            optimizer.zero_grad()
            # Backward pass
            if args.train_error == 'mse':
                acrunning_loss_mse.backward()
            else:
                running_loss.backward()
            # Apply the gradients
            optimizer.step()
            
        model.eval()

        with th.no_grad():

            running_test_loss = []

            # Get the batch

            test_loss = 0

            for i, data_test in enumerate(dataloader_test):
                # Get the batch
                batch, batch_gt = data_test
                # Transform the batch to a float Tensor for the model
                batch = th.Tensor(batch).float().to(device)
                batch_gt = th.Tensor(batch_gt).float().to(device)
                # Forward pass
                output = model.forward_with_prior(batch)
                # Compute the loss
                # error_mask_tiled = th.tile(error_mask, (*output.shape[:-2],1,1))
                # test_loss += F.mse_loss(output[error_mask_tiled == 1], batch_gt[error_mask_tiled == 1]).item()
                #compute second loss just for logging
                _, t_recon_loss, t_kl_loss, t_perceptual_loss = model.compute_loss(x = batch, 
                                x_true = batch_gt, 
                                x_out = output, 
                                prior = prior, 
                                posterior = posterior, 
                                beta = args.beta*beta_scheduler(epoch/N_epochs), 
                                alpha=args.alpha,
                                gamma=args.gamma,
                                foresight_factor = 0.9,
                                error_mask=error_mask)
                for test_recon_loss in t_recon_loss:
                    test_loss += test_recon_loss.cpu().detach().numpy()

            test_loss = test_loss / len(dataloader_test) #TODO: Sometimes test_Loss is NaN
            # Add the loss to the running loss
        
        

        # Save the model if the loss is lower than the previous one
        if min_loss is None:
            if not np.isnan(test_loss):
                min_loss = test_loss
        elif test_loss < min_loss:
            while True:
                try:
                    th.save(model.state_dict(), dir_path + '/VAEUnet_{}_test.pth'.format(args.benchmark))
                    print("Best Model saved at epoch {}".format(epoch))
                    min_loss = test_loss
                    break
                except:
                    print("Error while saving the model")
                    time.sleep(1)
                    continue
        else:
            while True:
                try:
                    th.save(model.state_dict(), dir_path + '/VAEUnet_{}_train.pth'.format(args.benchmark))
                    break
                except:
                    print("Error while saving the model")
                    time.sleep(1)
                    continue
        
        
        # Add the test loss to the tb writer
        writer.add_scalar('Test/Loss', test_loss, epoch)
        for i in range(len(t_recon_loss)):
            writer.add_scalar(f'Test/Loss_mse{i}', t_recon_loss[i], epoch)
        writer.add_scalar('Test/Loss_KL', t_kl_loss, epoch)
        writer.add_scalar('Test/Loss_perceptual', t_perceptual_loss, epoch)

        # Add the loss to the tb writer
        writer.add_scalar('Train/Loss', running_loss, epoch)
        for i in range(len(running_loss_mse)):
            writer.add_scalar(f'Train/Loss_mse{i}', running_loss_mse[i], epoch)
        writer.add_scalar('Train/Loss_KL', running_loss_kl, epoch)
        writer.add_scalar('Train/Loss_perceptual', running_loss_perceptual, epoch)

        # Print the loss
        print("\nEpoch: {}/{} Train Loss: {:e}, Recon loss: {:e}, KL loss: {:e}, Perceptual loss: {:e},  Test Loss: {:e}\n".format(epoch, N_epochs, running_loss.item(), acrunning_loss_mse, running_loss_kl.item(), running_loss_perceptual.item(), test_loss))



def train_optuna(trial):
    model = VAEUnet(input_shape=dataset.trajectories.shape[2:], n_channels_in=mapmemory*2, n_channels_out=mapmemory, bilinear=False, scale = args.scale).to(device)
    
    # Generate the parameters
    
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    L_KL_max = trial.suggest_float("L_KL_max", 3, 10.0, log=False)
    L_reconstruction = trial.suggest_float("L_reconstruction", 0.1, 15.0, log=False)
    L_perceptual = trial.suggest_float("L_perceptual", 0.1, 10.0, log=False)
    
    
    # Define the optimizer
    optimizer = th.optim.Adam(model.parameters(), lr = lr)
    # Define the number of epochs
    N_epochs = args.epochs
    # Remove the previous tensorboard log and create a new one with the current time
    dir_path = 'runs/optuna/VAEUnet_{}_{}'.format(args.benchmark, time.strftime("%Y%m%d-%H%M%S"))
    Path("runs/optuna/").mkdir(parents=True, exist_ok=True)
    os.system('rm -rf ' + dir_path)
    writer = tb.SummaryWriter(log_dir=dir_path, comment='VAEUnet_training_{}'.format(args.benchmark))
    for epoch in tqdm(range(N_epochs), desc="Epochs: "):
        model.train()
        for i, data in enumerate(dataloader):
            # Get the batch
            batch, batch_gt = data
            
            # Transform the batch to a float Tensor for the model
            with th.no_grad():
                batch = th.Tensor(batch).float().to(device)
                batch_gt = th.Tensor(batch_gt).float().to(device)

            # Forward pass
            output, prior, posterior = model(batch, batch_gt)
            try:
                loss, recon_loss, kl_loss, perceptual_loss = model.compute_loss(x = batch[:,1,:,:], 
                                            x_true = batch_gt, 
                                            x_out = output, 
                                            prior = prior, 
                                            posterior = posterior, 
                                            beta = L_KL_max*beta_scheduler(epoch/N_epochs), 
                                            alpha=L_reconstruction,
                                            gamma=L_perceptual,
                                            foresight_factor = 0.9,
                                            error_mask=error_mask)
            except:
                print("Error in loss computation")
                raise optuna.exceptions.TrialPruned()
            # Reset the gradients
            optimizer.zero_grad()
            # Backward pass
            loss.backward()
            # Apply the gradients
            optimizer.step()
            
        model.eval()

        with th.no_grad():
            test_loss = 0

            for i, data_test in enumerate(dataloader_test):
                # Get the batch
                batch, batch_gt = data_test
                # Transform the batch to a float Tensor for the model
                batch = th.Tensor(batch).float().to(device) 
                batch_gt = th.Tensor(batch_gt).float().to(device) 
                # Forward pass
                output = model.forward_with_prior(batch)
                # Compute the loss
                try:
                    _, t_recon_loss, t_kl_loss, t_perceptual_loss = model.compute_loss(x = batch, 
                                    x_true = batch_gt, 
                                    x_out = output, 
                                    prior = prior, 
                                    posterior = posterior, 
                                    foresight_factor = 0.9,
                                    error_mask=error_mask)
                except:
                    print("Error in loss computation")
                    raise optuna.exceptions.TrialPruned()
                for test_recon_loss in t_recon_loss:
                    test_loss += test_recon_loss.cpu().detach().numpy()

            test_loss = test_loss / len(dataloader_test)
            # Add the loss to the running loss
        
        

        # Save the model if the loss is lower than the previous one
        if epoch == 0:
            min_loss = test_loss
            if np.isnan(min_loss):
                print("bad initialization, restart training")
                exit()
        elif test_loss < min_loss:
            while True:
                try:
                    th.save(model.state_dict(), dir_path + '/VAEUnet_{}_test_trial_num_{}.pth'.format(args.benchmark, trial.number))
                    print("Best Model saved at epoch {}".format(epoch))
                    min_loss = test_loss
                    break
                except:
                    print("Error while saving the model")
                    time.sleep(1)
                    continue
        else:
            while True:
                try:
                    th.save(model.state_dict(), dir_path + '/VAEUnet_{}_train_trial_num_{}.pth'.format(args.benchmark, trial.number))
                    break
                except:
                    print("Error while saving the model")
                    time.sleep(1)
                    continue
        # Print the loss
        trial.report(min_loss, epoch)
        # Handle pruning based on the intermediate value.
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        

    return test_loss
        


if True:
    train()
else:
    study = optuna.create_study(direction="minimize")
    study.optimize(train_optuna, n_trials=30)
    
    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))

    print("Best trial:")
    trial = study.best_trial

    print("  Value: ", trial.value)

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))

    dir_path = 'runs/optuna/VAEUnet_{}_{}'.format(args.benchmark, time.strftime("%Y%m%d-%H%M%S"))
    ## Save the study
    study_name = dir_path + 'optuna_{}'.format(time.strftime("%Y%m%d-%H%M%S"))

    # Save using joblib
    joblib.dump(study, study_name)

