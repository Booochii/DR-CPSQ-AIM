import os
import shutil
import glob

# 1. Rename models directory to checkpoints
if os.path.exists("models") and os.path.isdir("models"):
    os.rename("models", "checkpoints")

# 2. Create target directories
dirs = ["dataset", "network", "training", "visualization"]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "__init__.py"), "w") as f:
        pass

# 3. Define file mappings
file_map = {
    "data_loader.py": "dataset/data_loader.py",
    "data_loader_multi.py": "dataset/data_loader_multi.py",
    "model.py": "network/model.py",
    "model_multi.py": "network/model_multi.py",
    "train.py": "training/train.py",
    "train_multi.py": "training/train_multi.py",
    "analyze_freq.py": "visualization/analyze_freq.py",
    "plot_ellipsoids.py": "visualization/plot_ellipsoids.py",
    "visualize_pipeline.py": "visualization/visualize_pipeline.py",
    "visualize_results.py": "visualization/visualize_results.py"
}

# 4. Process files
for old_name, new_name in file_map.items():
    if not os.path.exists(old_name):
        print(f"Skipping {old_name}, not found.")
        continue
    
    with open(old_name, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Update imports
    content = content.replace("from data_loader import", "from dataset.data_loader import")
    content = content.replace("from data_loader_multi import", "from dataset.data_loader_multi import")
    content = content.replace("from model import", "from network.model import")
    content = content.replace("from model_multi import", "from network.model_multi import")
    
    # Update model save paths
    content = content.replace("'models/", "'checkpoints/")
    content = content.replace('"models/', '"checkpoints/')
    
    # Inject sys.path for scripts
    if new_name.startswith("training/") or new_name.startswith("visualization/"):
        inject_code = "import sys\nimport os\nsys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
        if "import torch" in content:
            content = content.replace("import torch", inject_code + "\nimport torch", 1)
        elif "import argparse" in content:
            content = content.replace("import argparse", inject_code + "\nimport argparse", 1)
        else:
            content = inject_code + "\n" + content

    with open(new_name, "w", encoding="utf-8") as f:
        f.write(content)
    
    print(f"Processed and moved {old_name} -> {new_name}")
    os.remove(old_name)

print("Refactoring complete.")
