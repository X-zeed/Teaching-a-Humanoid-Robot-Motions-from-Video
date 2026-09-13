# Setup - WSL side (GVHMR / GMR)

WSL Ubuntu (WSL 2). GVHMR and GMR are Ubuntu-only, so both live here; the RL stage runs on Windows.
The GPU is shared with Windows - **do not run a GPU job in WSL while Isaac Sim is training.**

```
wsl -l -v          # check state
wsl                # enter
```

## GVHMR (already set up)
- Repo: `~/GVHMR` (upstream `zju3dv/GVHMR`)
- Conda env: `gvhmr`
- Outputs: `~/GVHMR/outputs/demo/`
- First motion, already copied to Windows:
  `C:\Bill\Project\GVHMR\MOVE2\hmr4d_results.pt` - 328 frames @ 30 fps, `smpl_params_global` present.

```
conda activate gvhmr
cd ~/GVHMR
python tools/demo/demo.py --video=<video.mp4> -s
```

## GMR (M1 - to set up)
Upstream `YanjieZe/GMR`, our fork `X-zeed/GMR`. Ubuntu / Python 3.10 / MuJoCo + mink.

```
conda create -n gmr python=3.10 -y
conda activate gmr
git clone https://github.com/X-zeed/GMR.git ~/GMR
cd ~/GMR && pip install -e .
```

### SMPL-X body models (manual, needs an account)
Register at <https://smpl-x.is.tue.mpg.de/> and download the SMPL-X models, then place them
where GMR's README asks (typically `~/GMR/assets/body_models/smplx/`). This step cannot be automated.

### Run
```
conda activate gmr
python scripts/gvhmr_to_robot.py --robot unitree_g1 --gvhmr_file <hmr4d_results.pt> --save_path <out.pkl>
python scripts/batch_gmr_pkl_to_csv.py ...   # -> csv for BeyondMimic
```
Verify the `.pkl` in the MuJoCo viewer before moving to M2.

## Moving files between Windows and WSL
Windows `C:\Bill\Project` is `/mnt/c/Bill/Project` inside WSL.
