from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as ea
import matplotlib.pyplot as plt
import numpy as np
import os

print_all=False
onlytrain=False
path="../runs/article_VAE/"
found=False
while not found:
    files = os.listdir(path)
    for file in files:
        if "VAEUnet_cpp_sim_test.pth" in file:
            found=True
    if not found:
        available=["static", "back"]
        for file in files:
            available.append(file)
        if len(available) ==3:
            aux=available[2]
        else:
            print("select a file from")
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

        if aux=="static":
            static=True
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
event_acc = ea(path) #/path/to/summary/folder
event_acc.Reload()
# Show all tags in the log file
print("available figures are:")
available=event_acc.Tags()
for i,data in enumerate(available):
    if i <6 or i == 8:
        if len(available[data]) > 0:
            print(f"{data}: {available[data]}")
    else:
        if available[data]:
            print(f"{data}: {available[data]}")
# exit()

#print returns ['Test/Loss', 'Test/Loss_mse', 'Test/Loss_KL', 'Test/Loss_perceptual', 'Train/Loss', 'Train/Loss_mse', 'Train/Loss_KL', 'Train/Loss_perceptual']

# E. g. get all values and steps of a scalar 
test_loss = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Test/Loss')]
test_loss_mse = [[(s.wall_time,s.step, s.value) for s in event_acc.Scalars(f'Test/Loss_mse{i}')] for i in range(5)]
test_loss_perceptual = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Test/Loss_perceptual')]
test_loss_kl = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Test/Loss_KL')]
train_loss = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Train/Loss')]
train_loss_mse = [[(s.wall_time,s.step, s.value) for s in event_acc.Scalars(f'Train/Loss_mse{i}')] for i in range(5)]
train_loss_perceptual = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Train/Loss_perceptual')]
train_loss_kl = [(s.wall_time,s.step, s.value) for s in event_acc.Scalars('Train/Loss_KL')]

test_loss = np.asarray(test_loss).T
test_loss_mse = np.asarray(test_loss_mse).T
test_loss_perceptual = np.asarray(test_loss_perceptual).T
test_loss_kl = np.asarray(test_loss_kl).T
train_loss = np.asarray(train_loss).T
train_loss_mse = np.asarray(train_loss_mse).T
train_loss_perceptual = np.asarray(train_loss_perceptual).T
train_loss_kl = np.asarray(train_loss_kl).T
# print(test_loss)
min_index=np.where(test_loss[2] == min(test_loss[2]))[0][0]

train_loss_cal=train_loss[2][min_index]
test_loss_cal=sum(test_loss_mse[2][:][min_index])
rain_loss_rec_cal=sum(train_loss_mse[2][:][min_index])
print(f"best epoch {min_index}: train:{train_loss_cal}; tlossrec:{rain_loss_rec_cal} test:{test_loss_cal}")

#plot it
if print_all:
    fig, axs = plt.subplots(2, 4, figsize = (10, 10))
    axs[0][0].set_title('Loss')
    axs[0][1].set_title('Loss_mse')
    axs[0][2].set_title('Loss_perceptual')
    axs[0][3].set_title('Loss_KL')
    axs[0][0].set_ylabel("Test")
    axs[1][0].set_ylabel("Train")

    axs[0][0].plot(test_loss[1],test_loss[2])
    axs[0][1].plot(test_loss_mse[1],test_loss_mse[2])
    axs[0][2].plot(test_loss_perceptual[1],test_loss_perceptual[2])
    axs[0][3].plot(test_loss_kl[1],test_loss_kl[2])
    axs[1][0].plot(train_loss[1],train_loss[2])
    axs[1][1].plot(train_loss_mse[1],train_loss_mse[2])
    axs[1][2].plot(train_loss_perceptual[1],train_loss_perceptual[2])
    axs[1][3].plot(train_loss_kl[1],train_loss_kl[2])
elif onlytrain:
    fig, axs = plt.subplots(1, 2, figsize = (10, 4))
    testloss=[[],[]]
    trainloss=[[],[]]
    for i in range(len(test_loss[1])):
        testloss[0].append(i+1)
        trainloss[0].append(i+1)
        testloss[1].append(sum(test_loss_mse[2][:][i]))
        trainloss[1].append(sum(train_loss_mse[2][:][i]))
    axs[0].set_title('Train Loss')
    axs[0].set_yscale('log')
    axs[0].grid(True, which="both")
    axs[0].plot(trainloss[0],trainloss[1])

    axs[1].set_title('Test Loss')
    axs[1].grid(True, which="both")
    axs[1].set_yscale('log')
    axs[1].plot(testloss[0],testloss[1])
else:
    fig, axs = plt.subplots(1, 3, figsize = (10, 4))
    axs[0].set_title('Loss_recon')
    axs[0].set_yscale('log')
    axs[1].set_yscale('log')
    axs[2].set_yscale('log')
    
    axs[1].set_title('Loss_perceptual')
    axs[2].set_title('Loss_KL')
    axs[0].plot(train_loss_mse[1][:],train_loss_mse[2][:])
    axs[0].legend(['t0', 't5', "t10", "t15", "t20"])
    axs[1].plot(train_loss_perceptual[1],train_loss_perceptual[2])
    axs[2].plot(train_loss_kl[1],train_loss_kl[2])




plt.savefig("test.png", bbox_inches='tight', pad_inches = 0, dpi=200, transparent = True)
plt.savefig("test.pdf")

