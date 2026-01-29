SAURONN: Self-supervised Assimilation with Uncertainty-aware Remote sensing for earth Observing using graph Neural Networks

A probabilistic data assimilation for Earth observation using diffusion models, transformers, and graph neural networks.



## Features
- PyTorch and TensorFlow implementations
- Diffusion-based generative modeling
- Multi-sensor satellite data fusion
- Meteorological data assimilation (ERA5, BUFR)
- Self-supervised pretraining
- Probabilistic uncertainty evaluation



## Data
- Sentinel-1 SAR
- Sentinel-2 Optical
- MODIS / VIIRS
- ERA5 reanalysis
- BUFR meteorological observations



## Training
bash
python earthobs/training/train_pytorch.py \
  --config configs/pytorch/diffusion.yaml
  
  
  
  
