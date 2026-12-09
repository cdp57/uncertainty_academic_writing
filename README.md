# Improving LLM Confidence Calibration for Science \& Engineering Question Answering
Large Language Models (LLMs) may produce claims that factually misrepresent what the authors report. In particular, models may overstate claims of papers and display overconfidence with respect to these claims, leading to safety concerns in high-risk AI-assisted scientific discovery. To improve confidence calibration in LLMs, we introduced two paradigms of approaches, prompting-based methods and meta-uncertainty, built upon previous confidence measures for science \& engineering question \& answering. We likewise extend our evaluation framework to assess model robustness to confirmation bias.

## Dependencies
In our project, we are coding with Python 3.10 with PyTorch 2.5 to evaluate model performance and confidence on QA datasets with supporting information provided. Other Python packages include 
- Transformers 5.10 for loading the models
- BitsAndBytes 0.46 for converting models into 4-bit NF4 quantization
- Huggingface_hub 1.0 for accessing Llama 3.2 and Qwen 3 models
- accerlate 1.0 and safetensors 0.5 supporting model loading in GPU environment
- datasets 3.0 to load the datasets on Hugging Face
- random package for shuffling the choices in SciQ dataset
- re package for parsing the answers
- Pandas 2.0 and NumPy 1.26 for data analysis
- Matplotlib 3.8 for data visualization
- tqdm 4.66 for progress display
- sentencepiece 0.1.99 for tokenization
- scikit-learn for logistic regression model

## Hardware Requirements
All results for artifact replication should be able to be run locally.
Depending on user hardware, it may be easier to run our quick reproduction script (see below) as a Google Colab file, potentially with access to a GPU. Each of our Python scripts should take less than a minute on a CPU. We estimate our quick reproduction script would take 3-5 minutes on a T4 GPU.

## Datasets
We used the [SciQ](https://huggingface.co/datasets/allenai/sciq) and [QASPER](https://huggingface.co/datasets/allenai/qasper) datasets in our project. SciQ is a QA dataset with a short paragraph as supporting information. Each question has 4 choices, and each possible answer is 1-3 words. For the QASPER dataset, it is a free-form QA with an academic article given as support. The SciQ dataset has 13.7k questions (~11.7k train/1k validation/1k test) and the QASPER dataset has 5k questions (~2.6k train/1k validation/1.4k test). It is worth noting that for the SciQ dataset, we used its test split with about 1000 questions, and for the QASPER dataset, we used its validation split, which contains about 1000 questions, so we used a similar number of questions from both datasets. They can be loaded with
```
from datasets import load_dataset
dataset = load_dataset("allenai/sciq")
```
and
```
from datasets import load_dataset
dataset = load_dataset("allenai/qasper")
```

## Models
We used Llama 3.2 1B and 3B models, and Qwen 3 1.7B and 4B models. These models can be loaded from HuggingFace at the following locations.
- Qwen/Qwen3-1.7B
- Qwen/Qwen3-4B
- meta-llama/Llama-3.2-1B-Instruct
- meta-llama/Llama-3.2-3B-Instruct

## Artifact

Given that our benchmark is computationally intensive to run, we give here an abbreviated version that uses our cached model outputs. We include a short demo to show our methods running on a small dataset sample of 10 questions, the code used to calculate meta-uncertainty from our saved model outputs (including the CSDS 447 stress tests in section 5.4 of our report), and the code to reproduce our report plots from the saved model outputs.

Our data artifacts are as follows
- summary.csv contains summary-level accuracy and confidence metrics
- meta_uncertainty_results.csv contains summary confidence calibration metrics
- per_example.csv contains comprehensive outputs for every question and every model

For pre-existing baselines, we reimplemented baselines, deriving prompts and methods from prior work. We do not use others' code directly, as our problem settings required some methodological changes (e.g., prompting guardrails for small LMs).

We use semantic entropy as defined here.

Sebastian Farquhar, Jannik Kossen, Lorenz Kuhn, and Yarin Gal. 2024. Detecting hallucinations in large language
models using semantic entropy. Nature 630, 8017 (jun 2024), 625–630. https://doi.org/10.1038/s41586-024-07421-0

We use structured self-report as defined here.

Chenjun Xu, Bingbing Wen, Bin Han, Robert Wolfe, Lucy Lu Wang, and Bill Howe. 2025. Do Language Models
Mirror Human Confidence? Exploring Psychological Insights to Address Overconfidence in LLMs. In Findings of
the Association for Computational Linguistics: ACL 2025, Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and
Mohammad Taher Pilehvar (Eds.). Association for Computational Linguistics, Vienna, Austria, 25655–25672. https://doi.org/10.18653/v1/2025.findings-acl.1316


## Artifact Setup

To setup an environment, first clone the repo and enter the repo directory.

```
git clone https://github.com/cdp57/uncertainty_academic_writing
```

Enter the Final_Artifact demonstration directory.

```
cd Final_Artifact
```

Then run our setup script to create a virtual environment.

```
python3 -m venv .venv
source .venv/bin/activate
```

or on Windows

```
python -m venv .venv
.venv\Scripts\activate.bat
```

Install the necessary packages

```
pip install -r ../requirements.txt
```

Run a sample of our methods with the Jupyter notebook below. Given that different machines may have different LLM hosting capabilities, we strong recommend running this file in Google Colab.

```
447_Quick_Reproduction.ipynb
```

Run our meta-uncertainty pipeline with

```
python3 code/meta_uncertainty.py
```

Table 1 in our paper is manually created in Overleaf from the summary.csv output
Table 2 in our appendix is manually created from the meta_uncertainty_results.csv output.

Figure 1

```
python3 code/plot_sciq_confidence_png_pdf.py
```

Figure 2

```
python3 code/paper_plots.py --plot fig2
```

Figure 3

```
python3 code/paper_plots.py --plot fig3
```

Figure 4
```
python3 code/paper_plots.py --plot fig4
```

