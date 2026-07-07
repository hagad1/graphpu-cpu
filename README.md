# This repository contains the code for the paper "A Probabilistic Circuit Framework for Interpretable Graph PU Learning" (UAI 2026)

## Code Description
- main.py: main script to run our proposed framework. It currently supports the following datasets: ['Cora', 'Pubmed', 'Citeseer', 'Wikics', 'Cornell', 'Chameleon', 'Squirrel', 'Actor', 'Wisconsin', 'Texas']. To run our framework, set dataset_name and specify parameters using the params_dict. The results presented in our paper have been conducted with the parameter settings defined in dataset_settings.py. By default, params_dict uses the parameters from dataset_settings.py.
- gpc.py: main functionalities of our framework including CPU, LP, and GNN predictions. By default, it runs CPU and CPU-LP to produce pseudo-labels and trains two GNNs, one with CPU-based pseudo-labels and one with CPU-LP-based pseudo-labels.
- gnn.py: Architecture & training for GNN
- pc.py: Architecture & training for PC
- pu_dataset.py: To convert non-binary graph datasets to binary.
- visualization.py: To create likelihood plots
- results_file.py: To summarize the results in a result_file.

## Dependencies
To run our code, the dependencies listed in the requirements.txt need to be installed.