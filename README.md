# MFCNet: A Multi-layer Feature Cascading Network for Semantic Segmentation of Marine Images

## Environment
Please refer to the `requirements.txt` file for the environment configuration we used.

## Datasets
The training and validation datasets can be downloaded from the following links
[MaStr1325](https://box.vicos.si/borja/viamaro/index.html) .


Your `/dataset` folder should look like this:

````
-- VOCdevkit
   |-- VOC2007
   |   |--ImageSets
   |   |   |--Segmentation
   |   |   |   |--train.txt
   |   |   |   |--val.txt
   |   |   |   |--trainval.txt
   |   |--JPEGImages
   |   |--SegmentationClass
   
````

## Training and Predicting
## Training and Testing
1. Download the pretrained backbone weights and put it into `model/data` folder. [base]()

2. Run `python train.py` for training and `python predict.py` for predicting. 

3. Our MFCNet was trained and evaluated on a single NVIDIA RTX 4090 GPU with 24GB of memory.

## Evaluation
Run `python get_miou.py` to obtain the evaluation results of a certain experiment.
# MFCNet

