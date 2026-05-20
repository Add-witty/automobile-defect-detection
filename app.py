from flask import Flask, request, jsonify
import torch
import json
import pandas as pd
from transformers import BertTokenizer, BertModel
import spacy
from textblob import TextBlob
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allow all origins

# Load the NLP model for preprocessing
nlp = spacy.load("en_core_web_sm")

# Load dataset for supervisor stats
df = pd.read_csv("dataset_defect_detection.csv")

# Compute supervisor efficiency
supervisor_stats = df.groupby(['Supervisor Names', 'Category']).agg(
    avg_downtime=('Downtime (Minutes)', 'mean'),
    count=('Defect Description', 'count')
).reset_index()

# Function to recommend the best supervisor
def recommend_supervisor(category):
    candidates = supervisor_stats[supervisor_stats['Category'] == category]
    if not candidates.empty:
        return candidates.loc[candidates['avg_downtime'].idxmin()]['Supervisor Names']
    return "No supervisor available"

# Function to generate summary
def generate_summary(text, category, severity, downtime, supervisor):
    summary = (
        f"Regarding '{text}': The diagnosis indicates a {category.lower()} issue with a severity level of {severity.lower()}. "
        f"The estimated resolution time is approximately {downtime / 60:.1f} hour(s), which may cause operational disruptions. "
        f"Immediate attention is advised, and {supervisor} is recommended to handle this case. "
        f"Ensuring a quick response will minimize downtime and maintain workflow efficiency."
    )
    return TextBlob(summary).string

# Load the tokenizer and model
TOKENIZER_PATH = "tokenizer"
MODEL_PATH = "new_def.pth"

tokenizer = BertTokenizer.from_pretrained(TOKENIZER_PATH)

# Load category and severity maps
with open("category_map.json", "r") as f:
    category_map = json.load(f)
with open("severity_map.json", "r") as f:
    severity_map = json.load(f)

category_id_to_name = {v: k for k, v in category_map.items()}
severity_id_to_name = {v: k for k, v in severity_map.items()}

# Define the BERT model class
class MultiTaskBERT(torch.nn.Module):
    def __init__(self, num_categories, num_severities):
        super(MultiTaskBERT, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.category_head = torch.nn.Linear(self.bert.config.hidden_size, num_categories)
        self.severity_head = torch.nn.Linear(self.bert.config.hidden_size, num_severities)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        category_logits = self.category_head(pooled_output)
        severity_logits = self.severity_head(pooled_output)
        return category_logits, severity_logits

# Load the model
model = MultiTaskBERT(len(category_map), len(severity_map))
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

# Text preprocessing function
def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    sentence = data.get("sentence", "")

    if not sentence:
        return jsonify({"error": "No input text provided"}), 400

    # Preprocess input
    cleaned_text = preprocess_text(sentence)
    inputs = tokenizer(cleaned_text, padding=True, truncation=True, max_length=512, return_tensors="pt")
    inputs.pop("token_type_ids", None)  # Remove token_type_ids if exists

    with torch.no_grad():
        category_logits, severity_logits = model(**inputs)
        category_probs = torch.softmax(category_logits, dim=-1)
        severity_probs = torch.softmax(severity_logits, dim=-1)
        category_pred = torch.argmax(category_probs, dim=-1).item()
        severity_pred = torch.argmax(severity_probs, dim=-1).item()
        category_confidence = category_probs[0, category_pred].item()
        severity_confidence = severity_probs[0, severity_pred].item()

    # Get predicted category and severity
    predicted_category = category_id_to_name[category_pred]
    predicted_severity = severity_id_to_name[severity_pred]

    # Estimate downtime
    estimated_downtime = round(category_confidence * severity_confidence * 500, 2)

    # Recommend supervisor
    recommended_supervisor = recommend_supervisor(predicted_category)

    # Generate summary
    summary_report = generate_summary(sentence, predicted_category, predicted_severity, estimated_downtime, recommended_supervisor)

    return jsonify({
        "category": predicted_category,
        "severity": predicted_severity,
        "downtime": estimated_downtime,
        "supervisor": recommended_supervisor,
        "summary": summary_report
    })

if __name__ == "__main__":
    app.run(debug=True)
