# LeadIntentAI – Sales Intent Classification and Action Recommendation

This project builds a 2-stage AI system to analyze full sales chat logs and provide two outputs:

1. **Lead Intent Prediction** using a fine-tuned BERT model
2. **Next Best Action Suggestion** using Phi-3 Mini (via Ollama)

Designed as a lightweight, standalone tool for SDRs and sales automation pipelines. Packaged with a Streamlit interface and trained on realistic sales dialogue.

---

## Features

- **8-Class Intent Classification**
  - Classes: Enrolled, Ghosted, Price Concern, Wants Demo, etc.
  - 95.1% accuracy on stratified validation split

- **LLM-Driven Action Generation**
  - Lightweight Phi-3 Mini runs via Ollama locally
  - Suggests single actionable sentence for SDR follow-up

- **Streamlit UI**
  - Upload or paste a sales chat
  - Get prediction + next step in real time

---

## Files in This Repository

| File | Purpose |
|------|---------|
| `lead-draft.ipynb` | Notebook for preprocessing, training, and evaluating BERT |
| `phi.py` | Streamlit app for real-time prediction and generation |
| `Sales Intent Poc Report.docx` | Project documentation and business use-case |
| `realworld_lead_intent_v2.json` | Training dataset (JSON format) |
| `requirements.txt` | Dependencies to run app and training pipeline |

---

## Dataset

- `realworld_lead_intent_v2.json` contains 8 labeled intent classes
- Preprocessed for compatibility with Hugging Face `datasets` library
- Cleaned, balanced, and shuffled for 80/20 train-test split

---

## Usage Instructions

1. Clone the repository

2. Install dependencies:
```bash
pip install -r requirements.txt
Download the fine-tuned BERT model checkpoint (see below)

Launch Streamlit app:

bash
Copy
Edit
streamlit run phi.py
Model Checkpoint
The fine-tuned model weights are not included due to GitHub size limits.

To run this project:

Download the trained BERT checkpoint from Kaggle:
Kaggle Model Link (Replace this with your actual link)

Or request access via:

Google Drive

Email

Directory structure should be:

pgsql
Copy
Edit
bert_sales_intent_model/
├── config.json
├── tokenizer.json
├── vocab.txt
├── special_tokens_map.json
├── model.safetensors
Prompt Template (for Phi-3 Mini via Ollama)
Used for LLM-based action generation in phi.py:

python
Copy
Edit
PROMPT = f"""
You're an AI sales assistant.

Your job is to read customer feedback from sales conversations and classify the **intent**. Then, suggest the **Next Best Action** to move the deal forward.

Only output the **Next Best Action** as a short, specific sentence.

Customer feedback: "{customer_input}"
Intent: {predicted_intent}
"""
Future Scope
CRM system tagging and webhook-based alerts

Slack/Teams integration for automated responses

Session-based storage and intent-drift monitoring

License
This project is licensed under the MIT License. See LICENSE for more details.

o a final polish pass.

After that, we ship the **poster generator repo** — and your portfolio will officially be job-market ready 
