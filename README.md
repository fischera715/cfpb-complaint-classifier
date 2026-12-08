# Consumer Complaint Classifier

A machine learning application that classifies consumer financial complaints into one of nine product categories using natural language processing and LoRA fine-tuning.

## Live Application

**[Launch the Consumer Complaint Classifier](https://cfpb-complaint-classifier-bx8qjtlbbsznddg8exjnez.streamlit.app/)**

Enter a consumer complaint narrative to receive a predicted product category.

## Model

- Base model: Qwen2.5-0.5B-Instruct
- Fine-tuning: Low-Rank Adaptation (LoRA)
- Training framework: PyTorch and Hugging Face PEFT
- Dataset: Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database
- Training approach: Balanced sample of 27,000 complaints across nine categories

## Technologies

- Python
- PySpark
- Azure Blob Storage
- PyTorch
- Hugging Face Transformers
- PEFT
- Streamlit

## Deployment

The application is hosted on Streamlit Community Cloud. The fine-tuned LoRA adapter is stored in Azure Blob Storage and loaded when the application starts.
