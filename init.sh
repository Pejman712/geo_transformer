#!/bin/bash
#SBATCH --time=20:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --gres=min-vram:16g
#SBATCH --output=logs/%j_exec_logs.out
#SBATCH --error=logs/%j_exec_logs.err


# Exit if a command fails, i.e., if it outputs a non-zero exit status.
set -e
 
# Get a newer GCC compiler and CUDA compilers
#module spider gcc/11.4.0
#module spider cuda/12.2.1
#nvidia-smi
# Activate environment
#echo " ---a--"
module load mamba
source activate geotransformer
module load triton-dev/2025.1-gcc
module load cuda/12.6.2
#echo " ---b--"
#source activate simplenet
#echo " ---c--"

 
# Run the script with the arguments: path to weights file, dataset
start=$(date +%s)
#python tools/preflight.py
#python train.py --config config.yaml 
cd /scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/experiments/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn
CUDA_VISIBLE_DEVICES=0 python trainval.py
#CUDA_VISIBLE_DEVICES=0 python test.py --snapshot=/scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/output/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn/snapshots/epoch-6.pth.tar
#python train_5.py
#python train_win5_se3.py
#python infer_trajectory_win5_se3.py
#ython train_all.py
#python infer_trajectory_5.py
#python eval.py --config eval_config.yaml --ckpt runs/geotrans/best.pth
#python stitch_sequence.py  --config config.yaml --ckpt runs/geotrans/best.pth --start 300 --count 200 --order poses --match_voxel 0.01 --map_voxel 0.10 --out jan3testoriginal.pcd
#python tools/preflight.py

end=$(date +%s)
echo " ---- Elapsed time to process dataset 0010: $(($end-$start)) seconds ----"
 
exit
 
