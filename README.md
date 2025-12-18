# Deep Learning Final Project 

This repo is based on:  
+ https://github.com/lucidrains/byol-pytorch
+ https://github.com/rbalestr-lab/lejepa
+ https://github.com/facebookresearch/moco-v3

## Reproducing Experiments

### LeJEPA and BYOL Variants
These scripts are located in the `lejepa/` directory.

- **LeJEPA:** Use `lejepa/train.bash`
- **BYOL:** Use `lejepa/train_byol.bash`
- **BYOL + SIGReg:** Use `lejepa/train_byol_sigreg.bash`

### Best Checkpoint
- **Best Checkpoint:** Use `moco-v3/vit_smaller_patch.bash`

## Environment Setup

- **MoCo Experiments:** To reproduce experiments with MoCo, please follow the original MoCo README (in `moco-v3/`) to build the environment.
- **BYOL / LeJEPA Experiments:** To reproduce with BYOL or LeJEPA, please follow the LeJEPA repository instructions (in `lejepa/`) to build the environment.

## Dataset Path
Please replace `[replace with your own data set path]` in the scripts and python files with the actual path to your dataset before running any experiments.
