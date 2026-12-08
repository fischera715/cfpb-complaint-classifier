
import streamlit as st
import torch
import tempfile
from pathlib import Path
from azure.storage.blob import BlobServiceClient
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

st.set_page_config(
    page_title="Consumer Complaint Classifier",
    page_icon="📋",
    layout="centered"
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

LABELS = [
    "Checking or savings account",
    "Credit card or prepaid card",
    "Credit reporting, credit repair services, or other personal consumer reports",
    "Debt collection",
    "Money transfer, virtual currency, or money service",
    "Mortgage",
    "Payday loan, title loan, or personal loan",
    "Student loan",
    "Vehicle loan or lease"
]

def make_prompt(complaint):
    label_list = "\n".join(f"- {label}" for label in LABELS)

    return f"""Classify the following consumer financial complaint into exactly one of these product categories:

{label_list}

Complaint:
{complaint}

Product category:"""


@st.cache_resource
def load_classifier():
    connection_string = st.secrets["AZURE_STORAGE_CONNECTION_STRING"]

    blob_service = BlobServiceClient.from_connection_string(
        connection_string
    )

    container = blob_service.get_container_client("model-adapter")

    adapter_path = Path(tempfile.gettempdir()) / "complaint_lora_adapter"
    adapter_path.mkdir(exist_ok=True)

    for filename in ["adapter_config.json", "adapter_model.safetensors"]:
        blob = container.get_blob_client(
            f"complaint_lora_adapter/{filename}"
        )

        file_path = adapter_path / filename

        with open(file_path, "wb") as file:
            file.write(blob.download_blob().readall())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False
    )

    model.eval()
    model.config.use_cache = True
    torch.set_num_threads(2)

    return tokenizer, model


def predict_category(complaint, tokenizer, model):
    prompt = make_prompt(complaint)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=509
    )

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    matches = [
        (generated.find(label), label)
        for label in LABELS
        if label in generated
    ]

    if matches:
        return min(matches)[1]

    return "Unable to determine a category"


st.title("Consumer Complaint Classifier")

st.write(
    "Enter a consumer financial complaint to predict "
    "which product category it belongs to."
)

complaint = st.text_area(
    "Consumer complaint narrative",
    height=220,
    placeholder="Enter the complaint narrative here..."
)

if st.button("Classify Complaint", type="primary"):
    if not complaint.strip():
        st.warning("Please enter a complaint first.")
    else:
        with st.spinner("Loading model and classifying complaint..."):
            try:
                tokenizer, model = load_classifier()
                prediction = predict_category(
                    complaint,
                    tokenizer,
                    model
                )

                st.success("Classification complete")
                st.subheader("Predicted Product Category")
                st.write(f"**{prediction}**")

            except Exception as error:
                st.error(f"Classification failed: {error}")

st.divider()

st.caption(
    "Powered by Qwen2.5-0.5B-Instruct and LoRA fine-tuning. "
    "Model adapter hosted in Azure Blob Storage."
)
