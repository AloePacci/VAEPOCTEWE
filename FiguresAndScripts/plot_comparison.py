from print_figures import Plotter
import numpy as np  
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable




###################################################
# Circular #
###################################################
data = np.load("losses_circular.npy")
gen1= data[0]
lin1= data[1]
tri1= data[2] 
circ1= data[3]
gen4= data[4]
lin4= data[5]
tri4= data[6]
circ4= data[7]
stat1 = data[8]
stat4 = data[9]

fig, axs = plt.subplots(1,3, sharey=True, figsize=(9, 3))

axs[0].set_title("Circular Expansion")
axs[0].set_yscale('log')
axs[0].plot(stat1, "darkolivegreen" , label="Baseline ρ=1", alpha=0.9)
axs[0].plot(stat4, "g", label="Baseline ρ=4", alpha=0.9)
axs[0].plot(tri1, 'sienna', label="Triangular ρ=1", alpha=0.5)
axs[0].plot(tri4, 'chocolate', label="Triangular ρ=4", alpha=0.5)
axs[0].plot(circ1, 'deepskyblue', label="Circular ρ=1", alpha=0.6)
axs[0].plot(circ4, 'skyblue', label="Circular ρ=4", alpha=0.6)
axs[0].plot(lin1, 'indigo', label="Linear ρ=1", alpha=0.5)
axs[0].plot(lin4, "mediumorchid",label="Linear ρ=4", alpha=0.5)
axs[0].plot(gen1, 'r', label="General ρ=1")
axs[0].plot(gen4, 'b', label="General ρ=4")

###################################################
# Triangular #
###################################################

data = np.load("losses_triangular.npy")
gen1= data[0]
lin1= data[1]
tri1= data[2] 
circ1= data[3]
gen4= data[4]
lin4= data[5]
tri4= data[6]
circ4= data[7]
stat1 = data[8]
stat4 = data[9]
axs[1].set_title("Triangular Dispersion")
axs[1].set_yscale('log')

axs[1].plot(stat1, "darkolivegreen" , label="Baseline ρ=1", alpha=0.9)
axs[1].plot(stat4, "g", label="Baseline ρ=4", alpha=0.9)
axs[1].plot(tri1, 'sienna', label="Triangular ρ=1", alpha=0.6)
axs[1].plot(tri4, 'chocolate', label="Triangular ρ=4", alpha=0.6)
axs[1].plot(circ1, 'deepskyblue', label="Circular ρ=1", alpha=0.5)
axs[1].plot(circ4, 'skyblue', label="Circular ρ=4", alpha=0.5)
axs[1].plot(lin1, 'indigo', label="Linear ρ=1", alpha=0.5)
axs[1].plot(lin4, "mediumorchid",label="Linear ρ=4", alpha=0.5)
axs[1].plot(gen1, 'r', label="General ρ=1")
axs[1].plot(gen4, 'b', label="General ρ=4")


###################################################
# Linear #
###################################################

data = np.load("losses_linear.npy")
gen1= data[0]
lin1= data[1]
tri1= data[2] 
circ1= data[3]
gen4= data[4]
lin4= data[5]
tri4= data[6]
circ4= data[7]
stat1 = data[8]
stat4 = data[9]

axs[2].set_title("Linear Dispersion")
axs[2].set_yscale('log')

axs[2].plot(stat1, "darkolivegreen" , label="Baseline ρ=1", alpha=0.9)
axs[2].plot(stat4, "g", label="Baseline ρ=4", alpha=0.9)
axs[2].plot(tri1, 'sienna', label="Triangular ρ=1", alpha=0.5)
axs[2].plot(tri4, 'chocolate', label="Triangular ρ=4", alpha=0.5)
axs[2].plot(circ1, 'deepskyblue', label="Circular ρ=1", alpha=0.5)
axs[2].plot(circ4, 'skyblue', label="Circular ρ=4", alpha=0.5)
axs[2].plot(lin1, 'indigo', label="Linear ρ=1", alpha=0.6)
axs[2].plot(lin4, "mediumorchid",label="Linear ρ=4", alpha=0.6)
axs[2].plot(gen1, 'r', label="General ρ=1")
axs[2].plot(gen4, 'b', label="General ρ=4")


axs[2].legend(bbox_to_anchor=(1.05, 0.95), fancybox=True,)
axs[0].grid(True, which="both", axis="y")   
axs[1].grid(True, which="both", axis="y")
axs[2].grid(True, which="both", axis="y")
axs[0].set_xticks([])
axs[1].set_xticks([])
axs[2].set_xticks([])


plt.tight_layout()
fig.savefig("test.pdf")
fig.savefig("test.png")
