# -*- coding: utf-8 -*-
"""
Created on Thu Jun  3 16:36:39 2021

@author: ZHANG
"""
from matplotlib import pyplot as plt
import numpy as np


# Subset size_AoC
X = np.linspace(30, 110, 21, endpoint=True).astype(int)
CNN1 = np.array([96.528, 96.528, 97.569, 97.569, 98.958, 97.917, 97.222, 97.569, 96.528, 97.222, 96.528, 96.875, 96.181, 97.569, 96.875, 97.222, 97.569, 97.917, 97.569, 98.264, 97.569])
CNN2 = np.array([66.319, 68.403, 70.833, 74.653, 76.389, 77.431, 78.125, 80.903, 81.944, 83.681, 83.681, 83.333, 85.069, 84.375, 84.375, 84.722, 85.764, 82.639, 84.028, 83.681, 85.417])
CNN3 = np.array([59.028, 60.069, 62.153, 63.889, 70.486, 72.917, 72.222, 75.000, 76.042, 77.083, 77.083, 77.431, 77.778, 79.514, 78.819, 78.472, 79.167, 77.431, 78.819, 78.472, 78.125])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN")
plt.plot(X,CNN2, color='blue', label="S-CNN")
plt.plot(X,CNN3, color='green', label="T-CNN")

plt.legend(loc='lower right')

plt.xlabel("Subset Size (Pixel)")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
        
plt.savefig('Subset size_AoC.png')
plt.close()



# # Subset size_TCoT
# X = np.linspace(30, 110, 21, endpoint=True).astype(int)
# CNN1 = np.array([65.945, 80.681, 92.673, 116.837, 137.034, 152.808, 177.813, 201.599, 229.625, 254.038, 282.622, 318.237, 338.229, 372.159, 418.566, 454.863, 492.447, 535.260, 566.390, 624.214, 685.148])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xlabel("Subset Size (Pixel)")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Subset size_TCoT.png')
# plt.close()




# # Subset size_AoP
# X = np.linspace(30, 110, 21, endpoint=True).astype(int)
# CNN1 = np.array([24.739, 23.874, 11.004, 13.501, 14.902, 9.909, 13.410, 8.644, 10.506, 7.032, 5.423, 7.079, 8.011, 4.712, 5.743, 7.495, 5.057, 9.976, 4.956, 6.237, 4.819])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="CNN1")

# plt.xlabel("Subset Size (Pixel)")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Subset size_AoP.png')
# plt.close()




# Subset size_TCoP
X = np.linspace(30, 110, 21, endpoint=True).astype(int)
CNN1 = np.array([0.877, 0.902, 0.928, 0.911, 0.946, 0.960, 0.961, 0.940, 0.993, 0.969, 0.973, 0.986, 1.041, 0.996, 1.020, 1.001, 1.026, 1.048, 1.050, 1.095, 1.097])

plt.title('Time Cost of Prediction')

plt.plot(X,CNN1, color='black', label="CNN1")

plt.xlabel("Subset Size (Pixel)")
plt.ylabel("Time Cost (s)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
min_1=np.argmin(CNN1)
plt.plot(X[min_1],CNN1[min_1],'ks')
show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

plt.savefig('Subset size_TCoP.png')
plt.close()












# Amount of basic units_AoC
X = np.linspace(1, 5, 5, endpoint=True).astype(int)
CNN1 = np.array([97.222, 97.222, 96.528, 96.528, 97.917])
CNN2 = np.array([81.597, 80.208, 82.292, 83.681, 80.903])
CNN3 = np.array([73.264, 74.653, 73.958, 73.958, 75.000])
CNN1_1 = np.array([97.222, 96.875, 96.875, 96.875, 97.222])
CNN2_1 = np.array([81.597, 83.333, 86.111, 81.944, 82.292])
CNN3_1 = np.array([73.264, 76.042, 77.778, 78.472, 77.431])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN with invariable kernel amount")
plt.plot(X,CNN2, color='blue', label="S-CNN with invariable kernel amount")
plt.plot(X,CNN3, color='green', label="T-CNN with invariable kernel amount")
plt.plot(X,CNN1_1, color='red', label="F-CNN with variable kernel amount", linestyle=':')
plt.plot(X,CNN2_1, color='blue', label="S-CNN with variable kernel amount", linestyle=':')
plt.plot(X,CNN3_1, color='green', label="T-CNN with variable kernel amount", linestyle=':')

plt.legend(loc='lower right')

plt.ylim((50, 100))
plt.xticks(np.arange(1, 6, 1))

plt.xlabel("Amount of Basic Units")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
max_1=np.argmax(CNN1_1)
plt.plot(X[max_1],CNN1_1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1_1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1_1[max_1]),xy=(X[max_1],CNN1_1[max_1]))
max_2=np.argmax(CNN2_1)
plt.plot(X[max_2],CNN2_1[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2_1[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2_1[max_2]),xy=(X[max_2],CNN2_1[max_2]))
max_3=np.argmax(CNN3_1)
plt.plot(X[max_3],CNN3_1[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3_1[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3_1[max_3]),xy=(X[max_3],CNN3_1[max_3]))
        
plt.savefig('Amount of basic units_AoC.png')
plt.close()



# # Amount of basic units_TCoT
# X = np.linspace(1, 5, 5, endpoint=True).astype(int)
# CNN1 = np.array([106.294, 177.355, 189.051, 209.209, 200.628])
# CNN1_1 = np.array([106.294, 203.673, 282.048, 343.049, 517.295])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="with invariable kernel amount")
# plt.plot(X,CNN1_1, color='black', label="with variable kernel amount", linestyle=':')

# plt.legend(loc='lower right')

# plt.xticks(np.arange(1, 6, 1))

# plt.xlabel("Amount of Basic Units")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))
# max_1=np.argmax(CNN1_1)
# plt.plot(X[max_1],CNN1_1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1_1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1_1[max_1]),xy=(X[max_1],CNN1_1[max_1]))
# min_1=np.argmin(CNN1_1)
# plt.plot(X[min_1],CNN1_1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1_1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1_1[min_1]),xy=(X[min_1],CNN1_1[min_1]))

# plt.savefig('Amount of basic units_TCoT.png')
# plt.close()




# # Amount of basic units_AoP
# X = np.linspace(1, 5, 5, endpoint=True).astype(int)
# CNN1 = np.array([8.551, 9.132, 7.965, 7.965, 8.810])
# CNN1_1 = np.array([8.551, 8.265, 7.415, 8.843, 6.062])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="with invariable kernel amount")
# plt.plot(X,CNN1_1, color='red', label="with variable kernel amount", linestyle=':')

# plt.legend(loc='lower left')

# plt.xticks(np.arange(1, 6, 1))

# plt.xlabel("Amount of Basic Units")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))
# max_1=np.argmax(CNN1_1)
# plt.plot(X[max_1],CNN1_1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1_1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1_1[max_1]),xy=(X[max_1],CNN1_1[max_1]))
# min_1=np.argmin(CNN1_1)
# plt.plot(X[min_1],CNN1_1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1_1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1_1[min_1]),xy=(X[min_1],CNN1_1[min_1]))

# plt.savefig('Amount of basic units_AoP.png')
# plt.close()




# # Amount of basic units_TCoP
# X = np.linspace(1, 5, 5, endpoint=True).astype(int)
# CNN1 = np.array([0.905, 0.891, 0.930, 0.947, 1.002])
# CNN1_1 = np.array([0.905, 0.917, 0.996, 1.048, 1.055])

# plt.title('Time Cost of Prediction')

# plt.plot(X,CNN1, color='black', label="with invariable kernel amount")
# plt.plot(X,CNN1_1, color='black', label="with variable kernel amount", linestyle=':')

# plt.legend(loc='lower right')

# plt.xticks(np.arange(1, 6, 1))

# plt.xlabel("Amount of Basic Units")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))
# max_1=np.argmax(CNN1_1)
# plt.plot(X[max_1],CNN1_1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1_1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1_1[max_1]),xy=(X[max_1],CNN1_1[max_1]))
# min_1=np.argmin(CNN1_1)
# plt.plot(X[min_1],CNN1_1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1_1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1_1[min_1]),xy=(X[min_1],CNN1_1[min_1]))

# plt.savefig('Amount of basic units_TCoP.png')
# plt.close()











# Amount of convolution layers_AoC
X = np.linspace(1, 3, 3, endpoint=True).astype(int)
CNN1 = np.array([96.528, 98.264, 95.833])
CNN2 = np.array([83.333, 85.764, 84.028])
CNN3 = np.array([77.778, 80.556, 78.472])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN")
plt.plot(X,CNN2, color='blue', label="S-CNN")
plt.plot(X,CNN3, color='green', label="T-CNN")

plt.legend(loc='lower right')

plt.ylim((62, 100))
plt.xticks(np.arange(1, 4, 1))

plt.xlabel("Amount of Convolution Layers")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
        
plt.savefig('Amount of convolution layers_AoC.png')
plt.close()



# # Amount of convolution layers_TCoT
# X = np.linspace(1, 3, 3, endpoint=True).astype(int)
# CNN1 = np.array([283.086, 798.720, 1286.498])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.arange(1, 4, 1))

# plt.xlabel("Amount of Convolution Layers")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution layers_TCoT.png')
# plt.close()




# # Amount of convolution layers_AoP
# X = np.linspace(1, 3, 3, endpoint=True).astype(int)
# CNN1 = np.array([7.345, 5.042, 5.076])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="CNN1")

# plt.xticks(np.arange(1, 4, 1))

# plt.xlabel("Amount of Convolution Layers")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution layers_AoP.png')
# plt.close()




# # Amount of convolution layers_TCoP
# X = np.linspace(1, 3, 3, endpoint=True).astype(int)
# CNN1 = np.array([0.987, 1.067, 1.243])

# plt.title('Time Cost of Prediction')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.arange(1, 4, 1))

# plt.xlabel("Amount of Convolution Layers")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution layers_TCoP.png')
# plt.close()












# Amount of fully connected layers_AoC
X = np.linspace(1, 4, 4, endpoint=True).astype(int)
CNN1 = np.array([97.569, 96.875, 96.875, 98.264])
CNN2 = np.array([82.986, 87.153, 88.542, 88.889])
CNN3 = np.array([77.431, 78.472, 81.597, 78.819])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN")
plt.plot(X,CNN2, color='blue', label="S-CNN")
plt.plot(X,CNN3, color='green', label="T-CNN")

plt.legend(loc='lower right')

plt.xticks(np.arange(1, 5, 1))
plt.ylim((62, 100))

plt.xlabel("Amount of Fully Connected Layers")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
        
plt.savefig('Amount of fully connected layers_AoC.png')
plt.close()



# # Amount of fully connected layers_TCoT
# X = np.linspace(1, 4, 4, endpoint=True).astype(int)
# CNN1 = np.array([291.020, 295.419, 286.538, 289.266])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.arange(1, 5, 1))
# plt.ylim((80, 380))

# plt.xlabel("Amount of Fully Connected Layers")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of fully connected layers_TCoT.png')
# plt.close()




# # Amount of fully connected layers_AoP
# X = np.linspace(1, 4, 4, endpoint=True).astype(int)
# CNN1 = np.array([8.013, 7.678, 5.855, 6.457])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="CNN1")

# plt.xticks(np.arange(1, 5, 1))
# plt.ylim((3, 9))

# plt.xlabel("Amount of Fully Connected Layers")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of fully connected layers_AoP.png')
# plt.close()




# # Amount of fully connected layers_TCoP
# X = np.linspace(1, 4, 4, endpoint=True).astype(int)
# CNN1 = np.array([0.977, 1.008, 1.066, 0.957])

# plt.title('Time Cost of Prediction')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.arange(1, 5, 1))
# plt.ylim((0.5, 1.2))

# plt.xlabel("Amount of Fully Connected Layers")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of fully connected layers_TCoP.png')
# plt.close()










# Amount of convolution kernels_AoC
X = np.array([1, 2, 4, 8, 16, 32, 64, 128])
CNN1 = np.array([92.361, 92.014, 95.139, 97.569, 97.222, 96.875, 97.222, 96.875])
CNN2 = np.array([66.319, 72.569, 81.944, 81.944, 82.986, 84.028, 84.722, 84.722])
CNN3 = np.array([53.125, 52.778, 54.167, 75.347, 77.431, 77.083, 77.431, 73.611])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN")
plt.plot(X,CNN2, color='blue', label="S-CNN")
plt.plot(X,CNN3, color='green', label="T-CNN")

plt.legend(loc='lower right')

plt.xticks(np.array([1, 2, 4, 8, 16, 32, 64, 128]))
plt.ylim((40, 100))

plt.xlabel("Amount of Convolution Kernels")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
        
plt.savefig('Amount of convolution kernels_AoC.png')
plt.close()



# # Amount of convolution kernels_TCoT
# X = np.array([1, 2, 4, 8, 16, 32, 64, 128])
# CNN1 = np.array([77.023, 83.645, 81.379, 102.144, 150.820, 288.424, 705.620, 4855.702])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.array([1, 2, 4, 8, 16, 32, 64, 128]))
# plt.ylim((0, 5000))

# plt.xlabel("Amount of Convolution Kernels")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution kernels_TCoT.png')
# plt.close()




# # Amount of convolution kernels_AoP
# X = np.array([1, 2, 4, 8, 16, 32, 64, 128])
# CNN1 = np.array([51.310, 29.139, 22.095, 10.836, 7.757, 9.701, 4.374, 6.99])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="CNN1")

# plt.xticks(np.array([1, 2, 4, 8, 16, 32, 64, 128]))
# plt.ylim((0, 60))

# plt.xlabel("Amount of Convolution Kernels")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution kernels_AoP.png')
# plt.close()




# # Amount of convolution kernels_TCoP
# X = np.array([1, 2, 4, 8, 16, 32, 64, 128])
# CNN1 = np.array([ 0.985, 0.989, 0.879, 0.963, 0.954, 1.081, 1.123, 1.432])

# plt.title('Time Cost of Prediction')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.array([1, 2, 4, 8, 16, 32, 64, 128]))
# plt.ylim((0.5, 1.6))

# plt.xlabel("Amount of Convolution Kernels")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Amount of convolution kernels_TCoP.png')
# plt.close()
















# Convolution kernel size_AoC
X = np.array([3, 5, 7, 9])
CNN1 = np.array([96.528, 97.569, 97.222, 97.222])
CNN2 = np.array([83.681, 85.069, 86.111, 84.722])
CNN3 = np.array([77.431, 78.472, 79.167, 80.208])

plt.title('Accuracy of Classification')

plt.plot(X,CNN1, color='red', label="F-CNN")
plt.plot(X,CNN2, color='blue', label="S-CNN")
plt.plot(X,CNN3, color='green', label="T-CNN")

plt.legend(loc='lower right')

plt.xticks(np.array([3, 5, 7, 9]))
plt.ylim((65, 100))

plt.xlabel("Convolution Kernel Size")
plt.ylabel("Validation Accuracy (%)")

max_1=np.argmax(CNN1)
plt.plot(X[max_1],CNN1[max_1],'ks')
show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
max_2=np.argmax(CNN2)
plt.plot(X[max_2],CNN2[max_2],'ks')
show_max='['+str(X[max_2])+', '+str(CNN2[max_2])+']'
plt.annotate(show_max,xytext=(X[max_2],CNN2[max_2]),xy=(X[max_2],CNN2[max_2]))
max_3=np.argmax(CNN3)
plt.plot(X[max_3],CNN3[max_3],'ks')
show_max='['+str(X[max_3])+', '+str(CNN3[max_3])+']'
plt.annotate(show_max,xytext=(X[max_3],CNN3[max_3]),xy=(X[max_3],CNN3[max_3]))
        
plt.savefig('Convolution kernel size_AoC.png')
plt.close()



# # Convolution kernel size_TCoT
# X = np.array([3, 5, 7, 9])
# CNN1 = np.array([302.622, 565.719, 999.296, 1560.330])

# plt.title('Time Cost of Training')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.array([3, 5, 7, 9]))
# plt.ylim((0, 2000))

# plt.xlabel("Convolution Kernel Size")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Convolution kernel size_TCoT.png')
# plt.close()




# # Convolution kernel size_AoP
# X = np.array([3, 5, 7, 9])
# CNN1 = np.array([6.809, 4.256, 5.931, 4.987])

# plt.title('Accuracy of Prediction')

# plt.plot(X,CNN1, color='red', label="CNN1")

# plt.xticks(np.array([3, 5, 7, 9]))
# plt.ylim((0, 10))

# plt.xlabel("Convolution Kernel Size")
# plt.ylabel("Mean Absolute Error (%)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Convolution kernel size_AoP.png')
# plt.close()




# # Convolution kernel size_TCoP
# X = np.array([3, 5, 7, 9])
# CNN1 = np.array([1.054, 1.087, 1.137, 1.262])

# plt.title('Time Cost of Prediction')

# plt.plot(X,CNN1, color='black', label="CNN1")

# plt.xticks(np.array([3, 5, 7, 9]))
# plt.ylim((0.5, 1.6))

# plt.xlabel("Convolution Kernel Size")
# plt.ylabel("Time Cost (s)")

# max_1=np.argmax(CNN1)
# plt.plot(X[max_1],CNN1[max_1],'ks')
# show_max='['+str(X[max_1])+', '+str(CNN1[max_1])+']'
# plt.annotate(show_max,xytext=(X[max_1],CNN1[max_1]),xy=(X[max_1],CNN1[max_1]))
# min_1=np.argmin(CNN1)
# plt.plot(X[min_1],CNN1[min_1],'ks')
# show_max='['+str(X[min_1])+', '+str(CNN1[min_1])+']'
# plt.annotate(show_max,xytext=(X[min_1],CNN1[min_1]),xy=(X[min_1],CNN1[min_1]))

# plt.savefig('Convolution kernel size_TCoP.png')
# plt.close()














