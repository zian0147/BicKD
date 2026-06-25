# BicKD Distillation Demo

This repository is a compact PyTorch demo for BicKD . 


## Environment

Create and activate the conda environment:

```bash
conda env create -f myenv.yml
conda activate dist
```

The environment file includes Python 3.10, PyTorch, torchvision, tensorboardX,
NumPy, and the other packages used by the training scripts.


## Demo Command

Run student distillation with:

```bash
python train_student.py \
  --dataset cifar100 \
  --path_t '/path/to/my/teacher_model'
  --model_s resnet8 \
  --distill BicKD \
  --epochs 240 \
  --batch_size 256 \
  --num_workers 1 \
  --trial 1 
```

The teacher model name is parsed from the parent folder of `--path_t`. For
example:

```text
./save/models/resnet32x4_vanilla/ckpt_epoch_240.pth
```




## Acknowledgements

This project builds on the excellent RepDistiller codebase:

- RepDistiller: https://github.com/HobbitLong/RepDistiller
