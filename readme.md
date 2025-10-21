# Multi-Turn Intent Classification Project

This project provides an **end-to-end zero-shot intent classifier** that predicts the **final intent of a customer** in WhatsApp-style business conversations using an **open-source DistilBERT MNLI model** (no paid APIs).

---

## 🎯 Objective

- **Input:**A JSON file containing one or more multi-turn conversations.Each conversation includes:

  ```json
  {
    "conversation_id": "conv_001",
    "messages": [
      {"sender": "user", "text": "Hi, I'm looking for a 2BHK in Dubai"},
      {"sender": "agent", "text": "Great! Any specific area in mind?"},
      {"sender": "user", "text": "Preferably Marina or JVC"},
      {"sender": "agent", "text": "What's your budget?"},
      {"sender": "user", "text": "Max 120k. Can we do a site visit this week?"}
    ]
  }
  ```
- **Output:**JSON and CSV files mapping each `conversation_id` to:

  - conversation_id
  - **predicted_intent**
  - **score** (confidence)
  - **rationale** (natural-language explanation)

| Label                         | Description                                                         |
| ----------------------------- | ------------------------------------------------------------------- |
| **Book Appointment**    | Customer wants to schedule a meeting, visit, or call.               |
| **Product Inquiry**     | Customer requests information or details about a product/service.   |
| **Pricing Negotiation** | Customer discusses price, discounts, or budget.                     |
| **Support Request**     | Customer reports an issue or seeks assistance.                      |
| **Follow-Up**           | Customer continues an old conversation or lacks a clear new intent. |

---

## 🧩 Project Structure

```
intent_project/
├── intent_classifier.py
├── output_results.csv
├── output_results.json
├── README.md
├── requirements.txt
└── sample_conversations.json
```

---

## ⚙️ Setup & Installation

### 1️⃣ Create a Python virtual environment (recommended)

```bash
python -m venv env
```

Activate it:

- **Windows:**
  ```bash
  env\Scripts\activate
  ```
- **macOS/Linux:**
  ```bash
  source env/bin/activate
  ```

### 2️⃣ Install required modules

```bash
pip install -r requirements.txt
```

#### ✅ Requirements:

```
torch==2.9.0
transformers==4.57.1
pandas==2.3.3
numpy==2.3.4
tqdm==4.67.1
regex==2025.10.22
requests==2.32.5
safetensors==0.6.2
huggingface-hub==0.35.3
tokenizers==0.22.1
python-dateutil==2.9.0.post0
pytz==2025.2
tzdata==2025.2
```

If you plan to use GPU acceleration (CUDA 12.x):

```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cu121
```

### 3️⃣ Model Download

The model (`typeform/distilbert-base-uncased-mnli`) will be **automatically downloaded** the first time you run the script.
Ensure you have an internet connection on first run.

---

## 🚀 Running the Script

### Basic Command

```bash
python intent_classifier.py sample_conversations.json output_results.json output_results.csv
```

### Command with optional arguments

```bash
python intent_classifier.py sample_conversations.json output_results.json output_results.csv   --last_n 6   --device cpu   --model typeform/distilbert-base-uncased-mnli
```

| Argument        | Description                                    |
| --------------- | ---------------------------------------------- |
| `input_file`  | Path to the JSON file containing conversations |
| `output_json` | Destination path for JSON results              |
| `output_csv`  | Destination path for CSV results               |
| `--last_n`    | Use only the last N messages per conversation  |
| `--device`    | Choose `cpu` or `cuda`                     |
| `--model`     | (Optional) Use a different Hugging Face model  |

---

## 📄 Example Output

**output_results.json**

```json
[
  {
    "conversation_id": "conv_001",
    "predicted_intent": "Book Appointment",
    "score": 0.9957,
    "rationale": "The conversation suggests confirming a viewing, indicating the customer’s intent is book appointment."
  }
]
```

**output_results.csv**

```
conversation_id,predicted_intent,score,rationale
conv_001,Book Appointment,0.9957,The conversation suggests confirming a viewing, indicating the customer’s intent is book appointment.
```

---

## 🧠 Model Logic (DistilBERT Zero-Shot)

The classifier uses the **zero-shot classification pipeline** from Hugging Face’s `transformers`.
It evaluates each conversation against natural-language *verbalizers* representing each intent and picks the highest-scoring one.

---

## 🧾 Quick Start

```bash
git clone https://github.com/mushraf-musthafa/intent_classification.git
cd intent_classification
pip install -r requirements.txt
python intent_classifier.py sample_conversations.json output_results.json output_results.csv
```

---
