import torch
print(torch.cuda.is_available())  # True if GPU works
print(torch.version.cuda)        # Should show 11.8
print(torch.cuda.get_device_name(0))  # NVIDIA GeForce RTX 2050
