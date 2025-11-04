import os

base_dir = 'dataset_waste_container'
for folder in os.listdir(base_dir):
    path = os.path.join(base_dir, folder)
    if os.path.isdir(path):
        print(folder, "→", len(os.listdir(path)), "imagens")
