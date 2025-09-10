import matplotlib.pyplot as plt
import numpy as np

# ROPE data extracted from logs
rope_epochs = list(range(1, 51))
rope_train_loss = [9.9997, 9.7392, 9.4735, 9.0526, 8.5266, 7.9749, 7.5115, 7.2226, 7.0598, 6.9185,
                   6.7834, 6.6605, 6.5544, 6.4641, 6.3864, 6.3178, 6.2562, 6.1998, 6.1482, 6.1001,
                   6.0535, 6.0104, 5.9683, 5.9267, 5.8870, 5.8485, 5.8098, 5.7732, 5.7366, 5.7004,
                   5.6662, 5.6320, 5.5981, 5.5659, 5.5331, 5.5026, 5.4716, 5.4411, 5.4109, 5.3815,
                   5.3522, 5.3238, 5.2960, 5.2677, 5.2399, 5.2128, 5.1860, 5.1594, 5.1319, 5.1060]

rope_val_loss = [9.7992, 9.6172, 9.2706, 8.7818, 8.2251, 7.6977, 7.3210, 7.1188, 6.9723, 6.8297,
                 6.6995, 6.5810, 6.4861, 6.4072, 6.3363, 6.2728, 6.2159, 6.1671, 6.1229, 6.0768,
                 6.0393, 5.9967, 5.9586, 5.9255, 5.8840, 5.8526, 5.8159, 5.7846, 5.7547, 5.7260,
                 5.6951, 5.6674, 5.6424, 5.6178, 5.5886, 5.5682, 5.5461, 5.5209, 5.5060, 5.4840,
                 5.4671, 5.4470, 5.4317, 5.4087, 5.3996, 5.3774, 5.3641, 5.3519, 5.3426, 5.3289]

# RPB data extracted from logs
rpb_epochs = list(range(1, 51))
rpb_train_loss = [10.2875, 10.2292, 10.1598, 10.0797, 10.0043, 9.9360, 9.8739, 9.8124, 9.7469, 9.6754,
                  9.5961, 9.5092, 9.4144, 9.3124, 9.2036, 9.0884, 8.9682, 8.8436, 8.7156, 8.5853,
                  8.4537, 8.3219, 8.1913, 8.0636, 7.9399, 7.8223, 7.7116, 7.6098, 7.5183, 7.4373,
                  7.3692, 7.3154, 7.2746, 7.2450, 7.2225, 7.2013, 7.1785, 7.1535, 7.1307, 7.1077,
                  7.0845, 7.0609, 7.0376, 7.0139, 6.9908, 6.9662, 6.9442, 6.9199, 6.8976, 6.8750]

rpb_val_loss = [10.2508, 10.1892, 10.1001, 10.0144, 9.9371, 9.8702, 9.8096, 9.7481, 9.6813, 9.6071,
                9.5245, 9.4337, 9.3348, 9.2285, 9.1156, 8.9971, 8.8740, 8.7472, 8.6176, 8.4866,
                8.3550, 8.2245, 8.0963, 7.9718, 7.8526, 7.7399, 7.6355, 7.5409, 7.4565, 7.3844,
                7.3264, 7.2828, 7.2508, 7.2271, 7.2063, 7.1836, 7.1567, 7.1323, 7.1081, 7.0836,
                7.0600, 7.0350, 7.0101, 6.9857, 6.9615, 6.9365, 6.9133, 6.8886, 6.8660, 6.8417]

# Create the plot
plt.figure(figsize=(10, 6))

# Plot all four lines
plt.plot(rope_epochs, rope_train_loss, 'b-', linewidth=2, label='ROPE Train Loss')
plt.plot(rope_epochs, rope_val_loss, 'b--', linewidth=2, label='ROPE Val Loss')
plt.plot(rpb_epochs, rpb_train_loss, 'r-', linewidth=2, label='RPB Train Loss')
plt.plot(rpb_epochs, rpb_val_loss, 'r--', linewidth=2, label='RPB Val Loss')

# Customize the plot
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training and Validation Loss: ROPE vs RPB', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.xlim(1, 50)
plt.ylim(5, 11)

# Save the plot
plt.savefig('rope_vs_rpb_training_loss.png', dpi=300, bbox_inches='tight')
plt.show()

print("Graph saved as 'rope_vs_rpb_training_loss.png'")