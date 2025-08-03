import streamlit as st
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification
import requests

# Set up Streamlit page config
st.set_page_config(page_title="Lead Intent & Next Action", page_icon="🤖")

# Load tokenizer & model
@st.cache_resource
def load_model():
    tokenizer = BertTokenizerFast.from_pretrained("./bert_sales_intent_model")
    model = BertForSequenceClassification.from_pretrained("./bert_sales_intent_model")
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# Label Map
label_map = {
    0: 'Enrolled',
    1: 'Ghosted',
    2: 'Information Gathering',
    3: 'Interested',
    4: 'Meeting Scheduled',
    5: 'Not Interested',
    6: 'Price Concern',
    7: 'Wants Demo'
}

# Phi3 Mini response function
def ask_phi3(full_text, intent):
    prompt = f"""
You are a senior SaaS sales strategist.

Sales transcript:
---
{full_text}
---

The predicted intent is: "{intent}"

Based on this, suggest ONE best next action for the sales rep.
Your response must be:
- Just one sentence
- No summaries
- Clear and realistic
"""
    try:
        res = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "phi3:mini", "prompt": prompt, "stream": False}
        )
        return res.json().get("response", "⚠️ No response from Phi3 Mini.")
    except Exception as e:
        return f"⚠️ Error contacting Phi3 Mini: {e}"

# Predict intent
def predict_intent(journey_text):
    inputs = tokenizer(journey_text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    return label_map[pred]

# Hardcoded leads
leads = {
    "lead_0003": [
        "Could you show us how this works in practice? in the manufacturing space. Keeping it in mind",
        "Ready to move forward with the demo setup while considering our current technical infrastructure"
    ],
    "lead_0012": [
        "Can we schedule a demo for next week? given our SaaS background",
        "Liked what we saw, when can we start testing? in the healthcare space",
        "The demo looked promising, need to discuss with team with our 5-person startup. In the pipeline",
        "The demo looked promising, need to discuss with team while considering our current technical infrastructure",
        "Discussing internally. Let's book the technical demo for our developers with our 100+ organization"
    ],
    "lead_0027": [
        "Could you show us how this works in practice? for customer onboarding",
        "Discussing internally. Want to proceed with full product demonstration for a enterprise with 1000+ users"
    ],
    "lead_9874": [
        "Would like to meet with your team for our enterprise with 1000+ users",
        "Closing meeting set for next week to make an informed decision for our organization"
    ],
    "lead_9901": [
        "On our radar. Would like to meet with your team regarding marketing campaigns",
        "Meeting was productive, need follow-up to make an informed decision for our organization",
        "Helpful meeting, want to continue conversation to ensure it aligns with our business objectives",
        "Meeting was productive, need follow-up in the non-profit space while considering our current technical infrastructure",
        "Decision meeting booked with executives and want to understand the implementation process"
    ]
}

# App UI
st.title("📈 Lead Intent & Sales Action Recommender")

for lead_id, journey in leads.items():
    latest_msg = journey[-1]
    full_text = "\n".join(journey)

    with st.expander(f"💬 {lead_id} - Latest: \"{latest_msg}\""):
        if st.button(f"Analyze Lead - {lead_id}"):
            with st.spinner("Analyzing..."):
                intent = predict_intent(full_text)
                phi_response = ask_phi3(full_text, intent)

            st.success(f"Predicted Intent: `{intent}`")
            st.markdown(f"💡 **Next Best Action (Phi3 Mini):** {phi_response}")
