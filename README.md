# Improving LLM Confidence Calibration for Science \& Engineering Question Answering
Information retrieval systems deployed over scientific papers may produce claims that factually misrepresent what the authors report. In particular, models may overstate claims of papers and display overconfidence with respect to these claims, leading to safety concerns in high-risk AI-assisted scientific discovery. To provide a method for confidence calibration in LLMs, we introduce a procedure that benchmarks answer correctness, evidence applicability, overt confidence, and latent confidence for scientific question answering. We likewise extend our benchmark to assess model robustness to confirmation bias. Finally, we suggest exploratory persona-based measures that may serve to mitigate LLM overconfidence concerns. 

## Dependencies
In our project, we are coding with Python 3.10 with PyTorch 2.5 to evaluate model performance and confidence on QA datasets with supporting information provided. Other Python packages include 
- Transformers 5.10 for loading the models
- BitsAndBytes 0.46 for converting Gemma 4 models into 4-bit NF4 quantization
- Huggingface_hub 1.0 for accessing Llama 3.2 and Gemma 4 models
- accerlate 1.0 and safetensors 0.5 supporting model loading in GPU environment
- datasets 3.0 to load the datasets on Hugging Face
- random package for shuffling the choices in SciQ dataset
- re package for parsing the answers
- Pandas 2.0 and NumPy 1.26 for data analysis
- Matplotlib 3.8 for data visualization
- tqdm 4.66 for progress display
- sentencepiece 0.1.99 for tokenization

The dependencies of our project can be installed with
```
pip install -r requirements.txt
```
Requirements vary slighly for the HPC implementation (see requirements_hpc.txt)

## Hardware Requirements
All results for artifact replication should be able to be run locally.

## Datasets
We used [SciQ](https://huggingface.co/datasets/allenai/sciq) and [QASPER](https://huggingface.co/datasets/allenai/qasper) datasets in our project. SciQ is a QA dataset with a short paragraph as supporting information. Each question has with 4 choices, each possible answer is 1-3 words, so we just used accuracy to measure model performance. For QASPER dataset, it is a free-form QA with given an academic article as support. The SciQ dataset has 13.7k questions (~11.7k train/1k validation/1k test) and the QASPER dataset has 5k questions (~2.6k train/1k validation/1.4k test). It is worth noting that for the SciQ dataset, we used its test split with 1000 questions, and for QASPER dataset, we used its validation split, which contains 1005 questions, so we used a similar number of questions from both datasets. They can be loaded with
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
We used Llama 3.2 1B and 3B models, and Qwen 3 1.7B and 4B models. The models are loaded with a code block such as:
```
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype,
    device_map="auto"
)
```

## Artifact

## Artifact Setup

To setup an environment, first clone the repo and enter the repo directory
```
git clone https://github.com/cdp57/uncertainty_academic_writing
```

Then run our setup script to create a virtual environment, set the HF cache, and install packages
```
chmod +x scripts/setup_env.sh
./scripts/setup_env.sh
```

Make sure to input your HF token. Then activate the virtual environment if necessary
```
source /mnt/vstor/courses/csds447/$USER/venv/bin/activate
```

Run a sample experiment with 
```
sbatch scripts/run_experiment_sample.sh
```

Run a full demo experiment with 
```
sbatch scripts/run_experiments.sh
```
