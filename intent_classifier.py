"""
intent_classifier.py (Zero-Shot DistilBERT with natural rationales)

Uses a zero-shot classifier (DistilBERT MNLI) to detect the final customer intent
in multi-turn conversations. Produces human-readable rationales.

Run:
  python intent_classifier.py sample_conversations.json output.json output.csv \
    --last_n 6 --device cpu --model typeform/distilbert-base-uncased-mnli
"""

import argparse
import json
import csv
import re
from typing import List, Dict, Tuple, Any
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# Canonical intent labels with descriptive verbalizers
VERBALIZERS = {
    "Book Appointment": [
        "booking a site visit",
        "scheduling an appointment",
        "setting up a meeting",
        "arranging a visit",
        "confirming a viewing"
    ],
    "Product Inquiry": [
        "asking for product information",
        "requesting details about a product",
        "expressing interest in a product",
        "inquiring about features or specs"
    ],
    "Pricing Negotiation": [
        "negotiating on price",
        "asking for discount or better price",
        "discussing budget or cost",
        "bargaining for a lower price"
    ],
    "Support Request": [
        "requesting technical help or support",
        "reporting a problem or issue",
        "asking for assistance with a problem"
    ],
    "Follow-Up": [
        "following up without a clear request",
        "checking in later",
        "continuing the conversation without a decision"
    ]
}

HYPOTHESIS = "The final customer intent at the end of the conversation is about {}."
APPT_REGEX = re.compile(r"\b(site visit|schedule|book|booking|appointment|meet|meeting|visit|viewing)\b", re.I)


def clean_message(message: str) -> str:
    text = (message or "").lower()
    text = re.sub(r"[^a-z0-9\s,\.\?\!\$]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_conversation(messages: List[Dict[str, str]], last_n: int = None) -> str:
    if last_n is not None and last_n > 0:
        messages = messages[-last_n:]

    cleaned_context = " | ".join(clean_message(m.get("text", "")) for m in messages)
    user_msgs = [m.get("text", "") for m in messages if m.get("sender", "").lower() == "user"]
    last_user = clean_message(user_msgs[-1]) if user_msgs else ""

    return f"FINAL_USER_MESSAGE: {last_user} || CONTEXT: {cleaned_context}"


def build_zero_shot_pipeline(model_name: str, device: str = "cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device_index = -1 if device == "cpu" else 0
    return pipeline("zero-shot-classification", model=model, tokenizer=tokenizer, device=device_index)


def predict_intent_zs(zs_pipe, conversation_text: str) -> Tuple[str, str, float]:
    best_label, best_score, best_phrase = None, -1.0, None

    for canonical_label, phrases in VERBALIZERS.items():
        out = zs_pipe(
            sequences=conversation_text,
            candidate_labels=phrases,
            hypothesis_template=HYPOTHESIS,
            multi_label=False,
        )
        score = float(out["scores"][0])
        phrase = out["labels"][0]
        if score > best_score:
            best_label, best_score, best_phrase = canonical_label, score, phrase

    rationale = (
        f"The conversation suggests {best_phrase}, "
        f"indicating the customer’s intent is {best_label.lower()}."
    )
    return best_label, rationale, best_score


def post_tiebreak(label: str, score: float, conversation_text: str) -> Tuple[str, float, str]:
    if score < 0.60 and label != "Book Appointment":
        m = re.search(r"FINAL_USER_MESSAGE:\s*(.*?)\s*\|\|", conversation_text)
        last_user = m.group(1) if m else conversation_text
        if APPT_REGEX.search(last_user or ""):
            return "Book Appointment", max(score, 0.55), (
                "The customer explicitly mentioned booking or visiting, suggesting an appointment intent."
            )
    return label, score, ""


def load_conversations(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must contain a list of conversations")
    for conv in data:
        if "conversation_id" not in conv or "messages" not in conv:
            raise ValueError("Each conversation must have 'conversation_id' and 'messages' keys")
    return data


def write_json(output_path: str, results: List[Dict[str, Any]]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def write_csv(output_path: str, results: List[Dict[str, Any]]) -> None:
    fieldnames = ["conversation_id", "predicted_intent", "score", "rationale"]
    with open(output_path, "w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn intent classification (zero-shot DistilBERT with natural rationales)")
    parser.add_argument("input_file", type=str, help="Path to the input JSON file containing conversations")
    parser.add_argument("output_json", type=str, help="Path to save the output predictions in JSON format")
    parser.add_argument("output_csv", type=str, help="Path to save the output predictions in CSV format")
    parser.add_argument("--last_n", type=int, default=None, help="If set, only use the last N messages from each conversation")
    parser.add_argument("--model", type=str, default="typeform/distilbert-base-uncased-mnli",
                        help="Hugging Face model name (default: DistilBERT MNLI).")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on (cpu|cuda)")
    args = parser.parse_args()

    zs_pipe = build_zero_shot_pipeline(args.model, device=args.device)
    conversations = load_conversations(args.input_file)
    results = []

    for conv in conversations:
        conv_id = conv["conversation_id"]
        messages = conv["messages"]
        processed = preprocess_conversation(messages, last_n=args.last_n)
        label, rationale, score = predict_intent_zs(zs_pipe, processed)
        adj_label, adj_score, nudge_note = post_tiebreak(label, score, processed)

        if nudge_note:
            rationale = f"{rationale} {nudge_note}"

        results.append({
            "conversation_id": conv_id,
            "predicted_intent": adj_label,
            "score": round(adj_score, 4),
            "rationale": rationale,
        })

    write_json(args.output_json, results)
    write_csv(args.output_csv, results)
    print(f"Processed {len(results)} conversations. Results saved to '{args.output_json}' and '{args.output_csv}'.")


if __name__ == "__main__":
    main()
