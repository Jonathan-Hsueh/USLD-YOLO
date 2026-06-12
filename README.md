# USLD-YOLO

This is a repository for the Unified Skin Lesion Detection system research by Jonathan Hsueh and Chao Tung Yang. Our goal is to assess whether attention systems can be used to further improve Skin Cancer detection in lots of different use cases. The repository is split up into a few sections, which describe tools to initialize, train, and assess performances on our datasets. Hope you have a wonderful day!

## Model/

This is the section that contains all the initialization tools. The backbone is created using template.py, which has the triple ensemble neural network architecture. Additionally, it contains multiple scripts to initialize attention maps and different backbones to test and try out. We use a tensor transform to reformat images. The last file is a trainer that lets you train this model. We would recommend using a different training script, however. 

## Ablation/ 

This section contains scripts to run training and analysis on our classifier. It contains the ablation trainer that trains multiple different assortments of the model, ie Swin Transformer, ResNet, Base Model without any attention, and the full system. It provides useful graphics such as the confusion matrix. Finally, the ablation_tester script lets you run different combinations of the models to see individual performance and structural harmonies. For example, you can test the Base Model with the YOLOv11 Malignant and YOLOv12 Benign. This is the script that implements the forwarding logic based on confidence. We use this to test our performance individually to engineer the perfect model. 

## YoloProcess/ 

This section contains training scripts and results for our YOLO models. We include scripts that turn the dataset into the standard 5-fold validation to help people recreate our experiment. We split it into two sections, benign and malignant, and we tested 5 YOLO models to see their individual results. We also contain scripts for training the RFDETR. The last files in this folder are processing and results analysis scripts. 

## Results/

This final section contains some of our classifier results, helping people understand how we calculated performance on our dataset. Included are the accuracy per epoch, confusion matrices, and the training and validation loss per epoch. These helped us to graph performance similar to YOLO's built-in results analyses to gain further insights for our paper. 

If you have any feedback or questions, please don't hesitate to reach out to me. 
