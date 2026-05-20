from fastapi import FastAPI
from pydantic import BaseModel
import torch
import spacy
from transformers import BertTokenizer, BertForSequenceClassification

app = FastAPI()

# Load BERT model
MODEL_PATH = "\defect_model_complete.pth"
TOKENIZER_PATH = "/tokenizer"

model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3)  # Adjust num_labels
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

tokenizer = BertTokenizer.from_pretrained(TOKENIZER_PATH)

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

# Text Preprocessing Function
def preprocess_text(text):
    doc = nlp(text.lower())  # Convert to lowercase and tokenize
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]  # Lemmatize & remove stopwords
    return " ".join(tokens)

# Request Body Schema
class InputData(BaseModel):
    text: str

@app.post("/predict")
def predict(data: InputData):
    cleaned_text = preprocess_text(data.text)  # Apply text preprocessing
    inputs = tokenizer(cleaned_text, return_tensors="pt", padding=True, truncation=True, max_length=128)

    with torch.no_grad():
        outputs = model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=1).tolist()
    return {"category": predictions[0]}  # Modify based on actual labels

# Run the API with: uvicorn backend:app --reload
