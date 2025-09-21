***

# PixelRNN Generative Modeling Project

## Overview

This folder contains an implementation of three generative models based on the Pixel Recurrent Neural Networks (PixelRNN) framework: PixelCNN, Row LSTM, and Diagonal BiLSTM, applied to the CIFAR-10 dataset. The models aim to capture pixel dependencies for generative image modeling and allow comparison of their performance in terms of loss metrics, convergence, and training efficiency under varying training conditions.

A detailed report summarizing methodology, experiments, and findings is included to document the scientific contributions and analyses conducted.

***

## Folder Structure

- **PixelRNN_Implementation.py**  
  The main standalone Python script implementing the PixelCNN, Row LSTM, and Diagonal BiLSTM architectures. Includes data loading, model training, evaluation, and result visualization. Supports GPU acceleration via PyTorch with CUDA.

- **Report.pdf**  
  The comprehensive research report in PDF format covering the background, theoretical foundations, detailed architectures, training setup, experiments, results, analysis, and conclusions. Follows the Springer LNCS template.

- **dataset/**  
  Contains the CIFAR-10 dataset batches required for training and testing. Ensure this folder is populated with the official CIFAR-10 batch files for successful data loading.

- **Testing Results/**  
  Directory containing experimental output such as plots of training and validation loss curves, result summaries, and any auxiliary logs generated during various runs.

***

## Report Content Summary

- **Introduction & Background**  
  Discussion on the importance of autoregressive generative models for images, overview of PixelRNN concepts, and a literature review.

- **Model Architectures**  
  Detailed description of PixelCNN (masked convolutions), Row LSTM (row-wise processing), and Diagonal BiLSTM (diagonal scanning) implementations.

- **Implementation Notes**  
  Important details such as CUDA compatibility issues in Jupyter notebooks leading to use of standalone Python scripts and mixed precision training strategies.

- **Training & Experimental Setup**  
  Description of data preprocessing, batch sizes, optimizer settings, and hardware used (NVIDIA GTX 1050 GPU).

- **Results & Analysis**  
  Quantitative comparison of model performances across multiple training regimes (3, 20, and 50 epochs). Includes tables of test loss, bits per dimension, training time, and plots for convergence behavior.

- **Discussion**  
  Insights into performance trends, computational trade-offs, model capacity considerations, and practical recommendations.

- **Conclusions & Future Directions**  
  Summary of findings and perspectives on further improvements and research avenues.

***

## Usage Instructions

1. **Environment Setup**  
   - Install Python 3.8 or higher.
   - Install required libraries:  
     `pip install torch torchvision torchaudio matplotlib numpy tqdm pillow`
   - Ensure proper CUDA-enabled PyTorch version if using GPU.

2. **Dataset Preparation**  
   - Download CIFAR-10 dataset batch files from official source.
   - Place dataset files under `dataset/` folder.

3. **Running the Code**  
   - Execute the training script from terminal/cmd in this directory:  
     `python PixelRNN_Implementation.py`
   - The script runs training for all models across predefined epochs and outputs results to console and saves comparison plots locally.

4. **Viewing Results**  
   - Consult the generated plots for visual analysis of training dynamics.
   - Refer to the PDF report (`Report.pdf`) for in-depth discussion and presentation-quality figures.

***

## Contact

For any inquiries or support, contact:  
[aalyanrkazmi@gmail.com](mailto:aalyanrkazmi@gmail.com)

