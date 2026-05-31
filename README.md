# Pose-Conditional DreamBooth

In this project, we focus on the problem of generating images of the subject humanoid (in our case, the **Unitree G1** model) following the pose of the reference image of another humanoid robot. The core tech stacks include: DreamBooth with LoRA for subject identity fine-tuning, with IP-Adapter for identity anchor. For generation with pose guidance from reference image, we have two extracted modes: OpenPose skeleton map or Depth map from DepthAnything V2, integrated to the base SDXL model via ControlNet. 

![Figure 1: Visualization of the proposed method](assets/visualization.png)
---

## Reproducing our environment

We recommend using a GPU machine with at least 16 GB of VRAM Memory, with around 80 GB of disk memory for storage. We provide the script for one-shot installation: 
```bash
bash install_env.sh
```

This includes the installation of UV virtual environment, which can be activated after installation: 
```bash
source .venv/bin/activate
```
---

## Quick start
For the OpenPose posemap inference, please run the following script: 
```bash
python run_exp_unitree.py  
```
We store the configs of the experiment under `config.yaml`, which consist of the prompt and negative prompt, scales of `ip_adapter`, `lora` and `controlnet`. 

For the Depth map inference, please run the following script: 
```bash
python run_exp_unitree_depth.py --pose-ref path/to/robot.jpg
```
Same as above, we also store the final configs in the `config.yaml` file, however, the script can also run ablation with different flags: `--pose-ref` for the reference pose-extracted image, and `--seed` for different combination of seeds. 