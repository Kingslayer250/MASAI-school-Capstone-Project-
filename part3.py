"""
==============================================================================
FLIPKART CAPSTONE: PART 3 - COMPLETE AI CUSTOMER SUPPORT SYSTEM  (v3)
==============================================================================
This module implements a full-featured, conversational Flipkart customer support
agent with:
  - 20-intent semantic + pattern hybrid classifier
  - 9-category modular knowledge base (JSON) + policy document RAG
  - Enhanced conversation memory with pronoun resolution & topic tracking
  - Entity extraction (order ID, product category, payment method, etc.)
  - Multi-question detection and splitting
  - Confidence-based response generation
  - Return Risk Model integration (Part 1 artifact, preserved)
  - Image Classifier integration (Part 2 artifact, preserved)

WHAT CHANGED FROM v2
---------------------
- Intent classifier: 6 keyword intents → 20 semantic intents using embedding
  cosine similarity + pattern fallback. Each intent has 8-15 exemplar
  sentences. Confidence score per intent.
- Knowledge base: Single policy_document.txt → 9 JSON knowledge files + policy
  document all indexed into FAISS for semantic retrieval.
- Conversation memory: Simple last_order_id → full topic tracking, entity
  memory, pronoun resolution ("it"/"they"/"the product" etc.).
- Entity extraction: Only ORD regex → also extracts product category, payment
  method, return reason, time references.
- Multi-question: Not supported → splits compound questions and answers each.
- Response generation: Rigid templates → conversational, knowledge-grounded,
  confidence-aware responses.
- Fallback: "I'm not sure I follow" → intelligent fallback with related
  category suggestions.
- All existing model integration (Part 1 RF, Part 2 ResNet-18) PRESERVED.
- FlipkartAgent class interface PRESERVED (app.py compatible).
==============================================================================
"""

import os
import re
import json
import pickle
import warnings
from io import BytesIO
from typing import TypedDict, List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

# LangChain & LangGraph Imports
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

# Deep learning (Part 2 model)
import torch
import torch.nn as nn
from torchvision import models as tv_models, transforms
from PIL import Image

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. PATHS & CONSTANTS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "knowledge_base")

RISK_ARTIFACT_PATH = os.path.join(ARTIFACTS_DIR, "return_risk_model.pickle")
IMAGE_ARTIFACT_PATH = os.path.join(ARTIFACTS_DIR, "image_classifier.pt")
POLICY_DOC_CANDIDATES = [
    os.path.join(BASE_DIR, "policy_document.txt"),
    os.path.join(os.path.dirname(BASE_DIR), "policy_document.txt"),
]
RECENT_ORDERS_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "recent_orders.csv"),
    os.path.join(os.path.dirname(BASE_DIR), "recent_orders.csv"),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot",
]

# ==============================================================================
# 1. INTENT EXEMPLARS — 20 intents with exemplar sentences
# ==============================================================================
INTENT_EXEMPLARS: Dict[str, List[str]] = {
    "return_risk": [
        "what is the return risk for this order",
        "is this order likely to be returned",
        "return probability for this product",
        "will this customer return the item",
        "check the risk of return",
        "predict if this will be returned",
        "how likely is a return for this order",
        "return risk assessment",
        "what are the chances of return",
        "analyze return risk",
    ],
    "return_policy": [
        "what is the return policy",
        "how many days do I have to return",
        "return window for electronics",
        "can I return this product",
        "is this item eligible for return",
        "what are the return conditions",
        "return policy for clothing",
        "which items cannot be returned",
        "non returnable products",
        "what items are non returnable",
        "return eligibility",
    ],
    "return_request": [
        "I want to return this product",
        "how do I return my order",
        "can I send this product back",
        "I don't want this item anymore can I return it",
        "initiate a return",
        "start the return process",
        "I need to return something",
        "how to return on Flipkart",
        "return this item please",
        "I want to send it back",
    ],
    "refund": [
        "how long does a refund take",
        "when will I get my refund",
        "refund process on Flipkart",
        "how does refund work",
        "refund timeline",
        "how will I receive my refund",
        "refund for my order",
        "how many days for refund",
        "will I get my money back",
        "refund to my bank account",
    ],
    "refund_status": [
        "where is my refund",
        "refund status check",
        "I haven't received my refund yet",
        "my refund is delayed",
        "when will my refund be processed",
        "check refund status",
        "refund not received",
        "has my refund been initiated",
        "track my refund",
        "refund is taking too long",
    ],
    "replacement": [
        "I want a replacement",
        "can I get a replacement",
        "replace this product",
        "exchange this item",
        "I need a new one sent",
        "send me a replacement",
        "replacement process",
        "how to get replacement",
        "swap this product",
        "I want to exchange this",
    ],
    "damaged_product": [
        "my product arrived damaged",
        "the item is broken",
        "package was damaged during delivery",
        "product has scratches and dents",
        "I received a damaged item",
        "the box was crushed and product is broken",
        "item was damaged in shipping",
        "my order arrived in bad condition",
        "the screen is cracked",
        "product was broken when I opened it",
    ],
    "wrong_product": [
        "I received the wrong item",
        "they sent me the wrong product",
        "this is not what I ordered",
        "wrong item delivered",
        "I got a different product",
        "the product doesn't match my order",
        "sent wrong color",
        "received something else entirely",
        "they delivered the wrong size",
        "this is a completely different item",
    ],
    "defective_product": [
        "this product doesn't work",
        "the item is defective",
        "product is not functioning properly",
        "it stopped working after one day",
        "the product is faulty",
        "device is malfunctioning",
        "product not working as expected",
        "it has a manufacturing defect",
        "the item is not turning on",
        "product quality is very poor",
    ],
    "order_status": [
        "where is my order",
        "what is the status of my order",
        "order status please",
        "what happened to my order",
        "show me my order details",
        "when will my order arrive",
        "order information",
        "tell me about my order",
        "check order status",
        "what's happening with my order",
    ],
    "order_tracking": [
        "track my order",
        "tracking information",
        "where is my delivery right now",
        "shipment tracking",
        "can I track my package",
        "delivery tracking details",
        "where is my shipment",
        "order tracking number",
        "live tracking of my delivery",
        "show me tracking status",
    ],
    "cancel_order": [
        "cancel my order",
        "I want to cancel this order",
        "how to cancel an order",
        "cancellation process",
        "can I cancel my order",
        "I changed my mind I want to cancel",
        "stop my order",
        "don't deliver this order",
        "I don't want this order anymore",
        "cancel this purchase",
    ],
    "payment_failed": [
        "my payment failed",
        "payment didn't go through",
        "money deducted but order not placed",
        "transaction failed",
        "payment error",
        "could not complete payment",
        "my payment keeps failing",
        "payment was declined",
        "charged but order not confirmed",
        "double charged for my order",
    ],
    "payment_refund": [
        "when will I get my money back on my card",
        "refund to my credit card",
        "refund to original payment method",
        "payment refund timeline",
        "how long for refund to my bank",
        "money not returned to my account",
        "refund to UPI",
        "will the refund come to my wallet",
        "how does payment reversal work",
        "refund to my debit card",
    ],
    "delivery_delay": [
        "my order is late",
        "delivery is delayed",
        "order hasn't arrived yet",
        "when will my delivery come",
        "expected delivery date has passed",
        "why is my order delayed",
        "delivery taking too long",
        "my package is stuck in transit",
        "order not delivered on time",
        "delayed shipment",
    ],
    "warranty": [
        "is this product under warranty",
        "warranty information",
        "how to claim warranty",
        "warranty period for this product",
        "what does warranty cover",
        "extended warranty",
        "manufacturer warranty",
        "warranty service center",
        "how long is the warranty",
        "is warranty still valid",
    ],
    "seller_issue": [
        "problem with the seller",
        "seller is not responding",
        "seller sent fake product",
        "complaint about seller",
        "seller dispute",
        "the seller is cheating",
        "report this seller",
        "seller policy issue",
        "bad seller experience",
        "seller selling counterfeit items",
    ],
    "general_support": [
        "how to contact Flipkart support",
        "customer care number",
        "I need help with my account",
        "Flipkart support options",
        "how to update my profile",
        "account settings",
        "Flipkart Plus membership",
        "how to use a coupon code",
        "current offers and deals",
        "SuperCoin rewards",
        "how to use gift card",
    ],
    "greeting": [
        "hi",
        "hello",
        "hey there",
        "good morning",
        "help me",
        "what can you do",
        "who are you",
        "what services do you offer",
        "hi I need help",
        "hey can you help me",
    ],
    "analyze_image": [
        "classify this image",
        "what product is in this photo",
        "identify this item",
        "analyze this product image",
        "what category is this product",
        "check this product photo",
        "verify this product image",
        "what is in this picture",
    ],
}

# Map intents to knowledge base categories for retrieval biasing
INTENT_TO_KB_CATEGORY: Dict[str, str] = {
    "return_risk": "return_risk",
    "return_policy": "return_policy",
    "return_request": "return_policy",
    "refund": "refund",
    "refund_status": "refund",
    "replacement": "replacement",
    "damaged_product": "replacement",
    "wrong_product": "replacement",
    "defective_product": "replacement",
    "order_status": "general_support",
    "order_tracking": "delivery",
    "cancel_order": "cancellation",
    "payment_failed": "payment",
    "payment_refund": "payment",
    "delivery_delay": "delivery",
    "warranty": "warranty",
    "seller_issue": "general_support",
    "general_support": "general_support",
}


# ==============================================================================
# 2. ENHANCED CONVERSATION MEMORY
# ==============================================================================
class ConversationMemory:
    """Enhanced multi-turn conversation memory with topic tracking,
    entity memory, and pronoun resolution."""

    def __init__(self, max_turns: int = 10):
        self.history: List[Dict[str, Any]] = []
        self.max_turns = max_turns
        # Tracked entities across conversation
        self.tracked_entities: Dict[str, Any] = {}

    def add_turn(self, user_query: str, agent_response: str,
                 intent: str = "general", order_id: Optional[str] = None,
                 entities: Optional[Dict[str, Any]] = None):
        turn = {
            "user": user_query,
            "agent": agent_response,
            "intent": intent,
            "order_id": order_id,
            "entities": entities or {},
        }
        self.history.append(turn)
        if len(self.history) > self.max_turns:
            self.history.pop(0)

        # Update tracked entities
        if order_id:
            self.tracked_entities["order_id"] = order_id
        if entities:
            for key, val in entities.items():
                if val:
                    self.tracked_entities[key] = val

    def last_order_id(self) -> Optional[str]:
        """Returns the most recently mentioned order id."""
        for turn in reversed(self.history):
            if turn.get("order_id"):
                return turn["order_id"]
        return self.tracked_entities.get("order_id")

    def last_intent(self) -> Optional[str]:
        """Returns the most recent intent for topic continuity."""
        if self.history:
            return self.history[-1].get("intent")
        return None

    def last_topic_category(self) -> Optional[str]:
        """Returns the KB category of the last topic."""
        last = self.last_intent()
        if last:
            return INTENT_TO_KB_CATEGORY.get(last)
        return None

    def get_tracked_entity(self, key: str) -> Optional[Any]:
        return self.tracked_entities.get(key)

    def resolve_pronouns(self, query: str) -> str:
        """Resolve pronouns like 'it', 'they', 'the product' using context."""
        lower = query.lower().strip()
        pronoun_patterns = [
            "it", "this", "that", "they", "them",
            "the product", "the item", "the order",
            "my order", "my product", "my item",
            "same item", "same product", "same order",
        ]

        has_pronoun = any(p in lower for p in pronoun_patterns)
        if not has_pronoun:
            return query

        # Try to find what the pronoun refers to
        product = self.tracked_entities.get("product_category")
        order_id = self.tracked_entities.get("order_id")

        context_hint = ""
        if product:
            context_hint += f" [context: product={product}]"
        if order_id:
            context_hint += f" [context: order={order_id}]"

        return query + context_hint

    def get_context_string(self) -> str:
        if not self.history:
            return "No previous conversation context."
        context = []
        for i, turn in enumerate(self.history, 1):
            context.append(
                f"Turn {i} [{turn.get('intent', '?')}] - "
                f"User: {turn['user']} | Agent: {turn['agent'][:120]}"
            )
        return "\n".join(context)

    def clear(self):
        self.history = []
        self.tracked_entities = {}


# ==============================================================================
# 3. ENTITY EXTRACTOR
# ==============================================================================
class EntityExtractor:
    """Extracts structured entities from user messages."""

    PRODUCT_CATEGORIES = [
        "electronics", "clothing", "footwear", "home appliances",
        "books", "toys", "mobile", "phone", "laptop", "tablet",
        "shoes", "shirt", "dress", "appliance", "furniture",
        "grocery", "beauty", "accessories", "watch", "camera",
    ]

    PAYMENT_METHODS = [
        "cod", "cash on delivery", "credit card", "debit card",
        "upi", "net banking", "emi", "wallet", "gift card",
        "google pay", "phonepe", "paytm",
    ]

    RETURN_REASONS = [
        "damaged", "broken", "defective", "wrong", "not working",
        "size issue", "not as described", "missing parts",
        "quality issue", "fake", "counterfeit", "doesn't fit",
        "color mismatch", "late delivery", "changed mind",
    ]

    @staticmethod
    def extract(query: str, memory: Optional[ConversationMemory] = None) -> Dict[str, Any]:
        lower = query.lower()
        entities: Dict[str, Any] = {}

        # Order ID
        order_match = re.search(r"ord\d{4,6}", lower, re.IGNORECASE)
        if order_match:
            entities["order_id"] = order_match.group(0).upper()
        elif memory and memory.last_order_id():
            # Check if query refers to an order context
            order_refs = ["it", "that order", "this order", "my order",
                          "the order", "same order", "risk", "detail"]
            if any(r in lower for r in order_refs):
                entities["order_id"] = memory.last_order_id()

        # Product category
        for cat in EntityExtractor.PRODUCT_CATEGORIES:
            if cat in lower:
                entities["product_category"] = cat.title()
                break

        # Payment method
        for pm in EntityExtractor.PAYMENT_METHODS:
            if pm in lower:
                entities["payment_method"] = pm.upper() if pm in ("cod", "upi", "emi") else pm.title()
                break

        # Return reason
        for reason in EntityExtractor.RETURN_REASONS:
            if reason in lower:
                entities["return_reason"] = reason
                break

        # Time references
        time_patterns = {
            "yesterday": "yesterday",
            "today": "today",
            "last week": "last week",
            "few days ago": "few days ago",
            "a week ago": "a week ago",
            "just now": "just now",
            "this morning": "this morning",
        }
        for pattern, val in time_patterns.items():
            if pattern in lower:
                entities["time_reference"] = val
                break

        return entities


# ==============================================================================
# 4. SEMANTIC INTENT CLASSIFIER
# ==============================================================================
class IntentClassifier:
    """Hybrid intent classifier using embedding cosine similarity + patterns."""

    def __init__(self, embeddings_model: HuggingFaceEmbeddings):
        self.embeddings = embeddings_model
        self.intent_vectors: Dict[str, np.ndarray] = {}
        self._build_intent_embeddings()

    def _build_intent_embeddings(self):
        """Pre-compute mean embedding for each intent's exemplars."""
        print("[IntentClassifier] Building intent embeddings...")
        for intent, exemplars in INTENT_EXEMPLARS.items():
            vectors = self.embeddings.embed_documents(exemplars)
            self.intent_vectors[intent] = np.mean(vectors, axis=0)
        print(f"[IntentClassifier] ✅ Built embeddings for {len(self.intent_vectors)} intents")

    def classify(self, query: str, has_image: bool = False,
                 has_order_id: bool = False,
                 memory: Optional[ConversationMemory] = None
                 ) -> List[Tuple[str, float]]:
        """Classify intent with confidence scores.
        Returns sorted list of (intent, confidence) tuples."""

        # Fast-path: image attached → analyze_image
        if has_image:
            return [("analyze_image", 0.95)]

        lower = query.lower().strip()

        # Pattern-based overrides for very high confidence cases
        pattern_result = self._pattern_check(lower, has_order_id)
        if pattern_result:
            return pattern_result

        # Semantic similarity
        query_vec = np.array(self.embeddings.embed_query(query))
        scores = {}
        for intent, vec in self.intent_vectors.items():
            if intent == "analyze_image":
                continue  # Skip unless image attached
            cosine = float(np.dot(query_vec, vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(vec) + 1e-9
            ))
            scores[intent] = max(0.0, cosine)

        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # Boost score if it aligns with conversation topic continuity
        if memory and memory.last_intent():
            last = memory.last_intent()
            for i, (intent, score) in enumerate(ranked):
                if intent == last:
                    ranked[i] = (intent, min(1.0, score + 0.05))
            ranked.sort(key=lambda x: x[1], reverse=True)

        return ranked[:5]  # Top 5 intents

    def _pattern_check(self, lower: str, has_order_id: bool
                       ) -> Optional[List[Tuple[str, float]]]:
        """Pattern-based high-confidence checks."""

        # Greeting patterns
        if lower.strip() in ("hi", "hello", "hey", "hey there", "good morning",
                              "good afternoon", "good evening", "namaste"):
            return [("greeting", 0.95)]

        # Very short greetings with help
        if lower.strip() in ("help", "help me", "what can you do",
                              "who are you", "what do you do"):
            return [("greeting", 0.90)]

        # Order ID with risk keywords → return_risk
        if has_order_id and any(w in lower for w in
                                ["risk", "likely to return", "will they return",
                                 "return probability", "predict"]):
            return [("return_risk", 0.92)]

        # Order ID with detail keywords → order_status
        if has_order_id and any(w in lower for w in
                                ["detail", "info", "about", "show me",
                                 "what is order"]):
            return [("order_status", 0.88)]

        # Order ID alone → default to return_risk
        if has_order_id and len(lower.split()) <= 3:
            return [("return_risk", 0.70)]

        # Cancel keywords (strong signal)
        if any(w in lower for w in ["cancel my order", "cancel this order",
                                     "i want to cancel", "cancellation"]):
            return [("cancel_order", 0.90)]

        return None


# ==============================================================================
# 5. MULTI-QUESTION SPLITTER
# ==============================================================================
class MultiQuestionSplitter:
    """Detects and splits compound questions."""

    CONJUNCTIONS = [" and ", " also ", " plus ", " as well as ", " additionally "]
    SEPARATORS = [". ", "? ", "! "]

    @staticmethod
    def split(query: str) -> List[str]:
        """Split a compound query into sub-queries."""
        # Count question marks — if > 1, likely multiple questions
        question_count = query.count("?")
        if question_count <= 1 and not any(c in query.lower() for c in
                                            MultiQuestionSplitter.CONJUNCTIONS):
            return [query]

        parts = []

        # Split by question marks first
        if question_count > 1:
            segments = re.split(r'\?', query)
            for seg in segments:
                seg = seg.strip()
                if len(seg) > 5:  # Minimum meaningful length
                    parts.append(seg + "?")
            if parts:
                return parts

        # Split by conjunctions connecting different topics
        for conj in MultiQuestionSplitter.CONJUNCTIONS:
            if conj in query.lower():
                idx = query.lower().index(conj)
                part1 = query[:idx].strip()
                part2 = query[idx + len(conj):].strip()
                if len(part1) > 5 and len(part2) > 5:
                    # Check if parts are about different topics
                    return [part1, part2]

        return [query]


# ==============================================================================
# 6. STATE DEFINITION
# ==============================================================================
class AgentState(TypedDict):
    query: str
    original_query: str
    order_id: Optional[str]
    image_bytes: Optional[bytes]
    intents: List[Tuple[str, float]]   # [(intent, confidence), ...]
    primary_intent: str
    primary_confidence: float
    entities: Dict[str, Any]
    policy_context: str
    knowledge_context: str
    risk_prediction: Optional[Dict[str, Any]]
    image_analysis: Optional[Dict[str, Any]]
    order_details: Optional[Dict[str, Any]]
    final_response: str
    sub_responses: List[str]


# ==============================================================================
# 7. PART 1 INTEGRATION — REAL RETURN-RISK MODEL (PRESERVED FROM v2)
# ==============================================================================
def load_return_risk_artifact() -> Optional[dict]:
    """Loads the trained artifact produced by part1_return_risk_prediction.py:
    {model, preprocessor, feature_names, categorical_cols, numerical_cols, ...}
    Returns None (with a clear console message) if Part 1 hasn't been run yet.
    """
    if os.path.exists(RISK_ARTIFACT_PATH):
        try:
            with open(RISK_ARTIFACT_PATH, "rb") as f:
                artifact = pickle.load(f)
            print(f"[Part3] ✅ Loaded trained return-risk model "
                  f"({artifact.get('model_type', 'unknown')}) from {RISK_ARTIFACT_PATH}")
            return artifact
        except Exception as e:
            print(f"[Part3][Warning] Failed to load return-risk artifact: {e}")
    else:
        print(f"[Part3][Info] No trained return-risk model found at {RISK_ARTIFACT_PATH}. "
              f"Run part1_return_risk_prediction.py first. Falling back to a heuristic scorer.")
    return None


def _heuristic_risk_score(row: pd.Series) -> float:
    """Transparent, documented rule-based fallback used ONLY when no trained
    model artifact is available, so the agent still degrades gracefully."""
    score = 0.15
    if row.get("Payment_Method") == "COD":
        score += 0.20
    if row.get("Discount_Applied", 0) >= 25:
        score += 0.15
    if row.get("Product_Category") in ("Clothing", "Footwear"):
        score += 0.10
    if row.get("Customer_Rating", 5) < 3.0:
        score += 0.20
    if row.get("Rating_Is_Missing", 0) == 1:
        score += 0.05
    if row.get("Product_Price", 0) > 10000:
        score -= 0.05
    return float(np.clip(score, 0.02, 0.97))


def predict_risk_node(state: AgentState, order_db: pd.DataFrame,
                      risk_artifact: Optional[dict]) -> AgentState:
    """Evaluates order return risk using the REAL Part 1 model when available,
    otherwise a documented heuristic fallback."""
    order_id = state.get("order_id")

    if not order_id or order_id not in order_db.index:
        state["risk_prediction"] = {
            "found": False,
            "order_id": order_id or "Unknown",
        }
        return state

    row_df = order_db.loc[[order_id]]
    row = row_df.iloc[0]

    method = None
    risk_prob = None

    if risk_artifact is not None:
        try:
            model = risk_artifact["model"]
            preprocessor = risk_artifact["preprocessor"]
            categorical_cols = risk_artifact["categorical_cols"]
            numerical_cols = risk_artifact["numerical_cols"]
            X = row_df[categorical_cols + numerical_cols]
            X_proc = preprocessor.transform(X)
            risk_prob = float(model.predict_proba(X_proc)[0][1])
            method = "trained Random Forest model (Part 1)"
        except Exception as e:
            print(f"[Part3][Warning] Real model inference failed, using heuristic: {e}")

    if risk_prob is None:
        risk_prob = _heuristic_risk_score(row)
        method = "heuristic scorer (no trained model found — run Part 1)"

    tier = "Low" if risk_prob < 0.33 else ("Medium" if risk_prob < 0.66 else "High")

    state["risk_prediction"] = {
        "found": True,
        "order_id": order_id,
        "category": row.get("Product_Category"),
        "price": float(row.get("Product_Price", 0)),
        "payment_method": row.get("Payment_Method"),
        "customer_rating": float(row.get("Customer_Rating", np.nan)),
        "risk_probability": risk_prob,
        "risk_tier": tier,
        "method": method,
    }
    return state


def order_details_node(state: AgentState, order_db: pd.DataFrame) -> AgentState:
    """Looks up raw order attributes without running the risk model."""
    order_id = state.get("order_id")
    if not order_id or order_id not in order_db.index:
        state["order_details"] = {"found": False, "order_id": order_id or "Unknown"}
        return state
    row = order_db.loc[order_id]
    state["order_details"] = {"found": True, "order_id": order_id, **row.to_dict()}
    return state


# ==============================================================================
# 8. PART 2 INTEGRATION — REAL IMAGE CLASSIFIER (PRESERVED FROM v2)
# ==============================================================================
def _build_resnet18_head(num_classes: int) -> nn.Module:
    """Rebuilds the exact architecture used in part2_image_classification.py."""
    model = tv_models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )
    return model


def load_image_classifier_artifact() -> Optional[dict]:
    """Loads the trained artifact produced by part2_image_classification.py."""
    if os.path.exists(IMAGE_ARTIFACT_PATH):
        try:
            checkpoint = torch.load(IMAGE_ARTIFACT_PATH, map_location=DEVICE)
            class_names = checkpoint.get("class_names", DEFAULT_CLASS_NAMES)
            model = _build_resnet18_head(checkpoint.get("num_classes", len(class_names)))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(DEVICE).eval()
            print(f"[Part3] ✅ Loaded trained ResNet-18 image classifier from {IMAGE_ARTIFACT_PATH}")
            return {"model": model, "class_names": class_names}
        except Exception as e:
            print(f"[Part3][Warning] Failed to load image classifier artifact: {e}")
    else:
        print(f"[Part3][Info] No trained image classifier found at {IMAGE_ARTIFACT_PATH}. "
              f"Run part2_image_classification.py first. Image analysis will be disabled.")
    return None


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def analyze_image_node(state: AgentState, image_artifact: Optional[dict]) -> AgentState:
    """Classifies an uploaded product image using the REAL Part 2 ResNet-18 model."""
    image_bytes = state.get("image_bytes")
    if not image_bytes:
        state["image_analysis"] = {"found": False, "reason": "no_image"}
        return state

    try:
        img = Image.open(BytesIO(image_bytes)).convert("L")
    except Exception as e:
        state["image_analysis"] = {"found": False, "reason": "decode_error", "error": str(e)}
        return state

    if image_artifact is None:
        state["image_analysis"] = {
            "found": True,
            "model_loaded": False,
            "method": "no trained model found — run Part 2 to enable real classification",
        }
        return state

    model = image_artifact["model"]
    class_names = image_artifact["class_names"]
    tensor = IMAGE_TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx = int(np.argmax(probs))
    top3_idx = probs.argsort()[-3:][::-1]

    state["image_analysis"] = {
        "found": True,
        "model_loaded": True,
        "predicted_class": class_names[top_idx],
        "confidence": float(probs[top_idx]),
        "top3": [(class_names[i], float(probs[i])) for i in top3_idx],
        "method": "trained ResNet-18 transfer-learning model (Part 2)",
    }
    return state


# ==============================================================================
# 9. ORDER DATABASE (PRESERVED FROM v2)
# ==============================================================================
def load_order_database() -> pd.DataFrame:
    """Loads order records with the EXACT feature schema the Part 1 model
    was trained on: Product_Category, Product_Price, Discount_Applied,
    User_Age, Order_Value, Payment_Method, Customer_Rating, Rating_Is_Missing.

    Looks for a real recent_orders.csv first; falls back to a small,
    clearly-labeled synthetic demo set so the app still works out of the box.
    """
    for path in RECENT_ORDERS_CSV_CANDIDATES:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path).set_index("Order_ID")
                print(f"[Part3] ✅ Loaded {len(df)} real orders from {path}")
                # Ensure tracking columns exist on loaded csv
                for col, default_val in [
                    ("Shipping_Origin", "Mumbai Warehouse"),
                    ("Current_Location", "In Transit - Hub"),
                    ("Estimated_Delivery", "In 2 days"),
                    ("Delivery_Status", "Shipped"),
                    ("Transit_History", "Dispatched -> Hub")
                ]:
                    if col not in df.columns:
                        df[col] = default_val
                return df
            except Exception as e:
                print(f"[Part3][Warning] Could not read {path}: {e}")

    demo_rows = {
        "ORD12345": dict(Product_Category="Electronics", Product_Price=14999, Discount_Applied=5,
                          User_Age=29, Order_Value=14999, Payment_Method="Credit Card",
                          Customer_Rating=4.5, Rating_Is_Missing=0,
                          Shipping_Origin="Flipkart Bangalore Seller Hub",
                          Current_Location="Out for Delivery - Bangalore South Center",
                          Estimated_Delivery="Today by 7:00 PM",
                          Delivery_Status="Out for Delivery",
                          Transit_History="11 Aug: Packed -> 12 Aug: Bangalore Sorting Office -> 13 Aug: Out for Delivery"),
        "ORD67890": dict(Product_Category="Clothing", Product_Price=1299, Discount_Applied=30,
                          User_Age=22, Order_Value=1299, Payment_Method="COD",
                          Customer_Rating=3.0, Rating_Is_Missing=1,
                          Shipping_Origin="Flipkart Mumbai Warehouse",
                          Current_Location="In Transit - Pune Sorting Facility",
                          Estimated_Delivery="15th August 2026",
                          Delivery_Status="In Transit",
                          Transit_History="12 Aug: Dispatched from Mumbai -> 13 Aug: Pune Facility"),
        "ORD99999": dict(Product_Category="Footwear", Product_Price=3499, Discount_Applied=15,
                          User_Age=35, Order_Value=3499, Payment_Method="UPI",
                          Customer_Rating=3.8, Rating_Is_Missing=0,
                          Shipping_Origin="Delhi NCR Fulfillment Center",
                          Current_Location="Delivered to Customer",
                          Estimated_Delivery="Delivered on 12th August 2026",
                          Delivery_Status="Delivered",
                          Transit_History="10 Aug: Shipped -> 11 Aug: Local Delivery Station -> 12 Aug: Delivered"),
        "ORD11111": dict(Product_Category="Home Appliances", Product_Price=22999, Discount_Applied=10,
                          User_Age=41, Order_Value=22999, Payment_Method="Debit Card",
                          Customer_Rating=4.2, Rating_Is_Missing=0,
                          Shipping_Origin="Kolkata Fulfillment Center",
                          Current_Location="Kolkata Warehouse",
                          Estimated_Delivery="16th August 2026",
                          Delivery_Status="Packed & Ready",
                          Transit_History="13 Aug: Order Confirmed & Packed"),
        "ORD22222": dict(Product_Category="Books", Product_Price=499, Discount_Applied=0,
                          User_Age=26, Order_Value=499, Payment_Method="Net Banking",
                          Customer_Rating=4.9, Rating_Is_Missing=0,
                          Shipping_Origin="Chennai Seller Hub",
                          Current_Location="Delivered",
                          Estimated_Delivery="Delivered on 10th August 2026",
                          Delivery_Status="Delivered",
                          Transit_History="08 Aug: Shipped -> 09 Aug: Chennai Sorting Office -> 10 Aug: Delivered"),
        "ORD33333": dict(Product_Category="Toys", Product_Price=899, Discount_Applied=20,
                          User_Age=31, Order_Value=899, Payment_Method="COD",
                          Customer_Rating=2.4, Rating_Is_Missing=1,
                          Shipping_Origin="Hyderabad Warehouse",
                          Current_Location="Returned to Warehouse",
                          Estimated_Delivery="Delayed - Delivery Attempt Failed (Incorrect Address)",
                          Delivery_Status="Delivery Attempt Failed",
                          Transit_History="11 Aug: Shipped -> 12 Aug: Out for Delivery -> 12 Aug: Address Undeliverable"),
    }
    df = pd.DataFrame.from_dict(demo_rows, orient="index")
    df.index.name = "Order_ID"
    print(f"[Part3][Info] No recent_orders.csv found — using {len(df)} synthetic demo orders with tracking info.")
    return df


# ==============================================================================
# 10. KNOWLEDGE BASE MANAGER — multi-KB + policy doc FAISS indexing
# ==============================================================================
def _load_policy_text() -> tuple:
    for path in POLICY_DOC_CANDIDATES:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read(), path
    return None, None


def _load_knowledge_base_files() -> List[Document]:
    """Load all JSON knowledge base files and convert to Documents."""
    docs = []
    if not os.path.isdir(KNOWLEDGE_BASE_DIR):
        print(f"[Part3][Info] No knowledge_base/ directory found at {KNOWLEDGE_BASE_DIR}")
        return docs

    for filename in sorted(os.listdir(KNOWLEDGE_BASE_DIR)):
        if not filename.endswith(".json"):
            continue
        filepath = os.path.join(KNOWLEDGE_BASE_DIR, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                entries = json.load(f)
            for entry in entries:
                content = f"Q: {entry['question']}\nA: {entry['answer']}"
                metadata = {
                    "source": filename,
                    "category": entry.get("category", ""),
                    "id": entry.get("id", ""),
                    "tags": entry.get("tags", []),
                }
                docs.append(Document(page_content=content, metadata=metadata))
            print(f"[Part3] ✅ Loaded {len(entries)} entries from knowledge_base/{filename}")
        except Exception as e:
            print(f"[Part3][Warning] Failed to load {filepath}: {e}")

    return docs


def build_or_load_vectorstore(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Builds a FAISS index over:
    1. All knowledge base JSON files
    2. The real Flipkart policy document (chunked)
    Falls back to built-in summaries if nothing is available.
    """
    all_docs = []

    # 1. Load knowledge base JSON files
    kb_docs = _load_knowledge_base_files()
    all_docs.extend(kb_docs)

    # 2. Load and chunk the policy document
    text, path = _load_policy_text()
    if text:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=450, chunk_overlap=60,
            separators=["\nSECTION", "\n\n", "\n", ". ", " "],
        )
        chunks = [c.strip() for c in splitter.split_text(text) if c.strip()]
        policy_docs = [Document(page_content=c, metadata={"source": "policy_document.txt",
                                                           "category": "policy"})
                       for c in chunks]
        all_docs.extend(policy_docs)
        print(f"[Part3] ✅ Indexed {len(policy_docs)} policy chunks from {path}")

    # 3. Fallback if nothing loaded
    if not all_docs:
        fallback_policies = [
            "Flipkart Return Policy: Electronics items have a 10-day replacement guarantee if defective or damaged upon delivery.",
            "Flipkart Return Policy: Clothing and Fashion accessories can be returned within 30 days for size or fitting issues, unused and with tags attached.",
            "Flipkart Return Policy: Refund processing takes 5 to 7 business days for prepaid orders after the returned item passes quality check.",
            "Flipkart Return Policy: Damaged or missing items must be reported within 48 hours of delivery along with photographic evidence.",
            "Flipkart Return Policy: Non-returnable categories include innerwear, personal care, software licenses, and redeemed gift cards.",
        ]
        all_docs = [Document(page_content=p, metadata={"source": "fallback",
                                                        "category": "policy"})
                    for p in fallback_policies]
        print("[Part3][Info] No knowledge files or policy document found — using built-in fallbacks.")

    print(f"[Part3] 📚 Total documents indexed in FAISS: {len(all_docs)}")
    return FAISS.from_documents(all_docs, embeddings)


def retrieve_knowledge_node(state: AgentState, vectorstore: FAISS) -> AgentState:
    """Retrieves relevant knowledge from FAISS, biased toward the detected intent category."""
    query = state["query"]
    intent = state.get("primary_intent", "general_support")
    target_category = INTENT_TO_KB_CATEGORY.get(intent)

    # Retrieve more results and then filter/rank by category
    docs = vectorstore.similarity_search(query, k=8)

    # Separate category-matching and other docs
    matching = [d for d in docs if d.metadata.get("category") == target_category]
    others = [d for d in docs if d.metadata.get("category") != target_category]

    # Prioritize matching category, fill with general results
    prioritized = (matching[:3] + others[:2]) if matching else docs[:4]

    # Build context strings
    knowledge_parts = []
    policy_parts = []
    for doc in prioritized:
        if doc.metadata.get("source") == "policy_document.txt":
            policy_parts.append(f"• {doc.page_content}")
        else:
            knowledge_parts.append(f"• {doc.page_content}")

    state["knowledge_context"] = "\n\n".join(knowledge_parts) if knowledge_parts else ""
    state["policy_context"] = "\n\n".join(policy_parts) if policy_parts else ""

    return state


# ==============================================================================
# 11. RESPONSE GENERATOR — conversational, confidence-aware
# ==============================================================================
def _risk_bar(prob: float, width: int = 20) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def _format_knowledge_answer(knowledge_context: str) -> str:
    """Extract clean answers from knowledge context Q&A pairs."""
    if not knowledge_context:
        return ""
    answers = []
    for block in knowledge_context.split("\n\n"):
        block = block.strip()
        if block.startswith("• Q:"):
            # Extract just the answer part
            parts = block.split("\nA: ", 1)
            if len(parts) == 2:
                answer = parts[1].strip()
                answers.append(answer)
            else:
                answers.append(block.lstrip("• "))
        elif block.startswith("• "):
            answers.append(block.lstrip("• "))
    return "\n\n".join(answers) if answers else knowledge_context


def generate_response_node(state: AgentState) -> AgentState:
    """Generate conversational, confidence-aware response."""
    intent = state.get("primary_intent", "general_support")
    confidence = state.get("primary_confidence", 0.0)
    knowledge = state.get("knowledge_context", "")
    policy = state.get("policy_context", "")

    kb_answer = _format_knowledge_answer(knowledge)

    # ──────────────────────────────────────────────────────────────────────
    # INTENT-SPECIFIC RESPONSES
    # ──────────────────────────────────────────────────────────────────────

    if intent == "return_risk":
        r = state.get("risk_prediction") or {}
        if not r.get("found"):
            oid = r.get("order_id", "Unknown")
            if oid == "Unknown" or oid is None:
                response = (
                    "I can check the return risk for any order in our database. "
                    "Could you provide the order ID? It looks like **ORD** followed "
                    "by digits, for example **ORD12345**."
                )
            else:
                response = (
                    f"❓ I couldn't find order **{oid}** in the database. "
                    f"Please double-check the order ID (format: ORD followed by digits, e.g. ORD12345)."
                )
        else:
            prob = r["risk_probability"]
            factors = []
            if r.get("payment_method") == "COD":
                factors.append("Cash on Delivery payment")
            cat = r.get("category", "")
            if cat in ("Clothing", "Footwear"):
                factors.append(f"{cat} category (higher return rate)")
            rating = r.get("customer_rating", 5)
            if not np.isnan(rating) and rating < 3.5:
                factors.append(f"lower customer rating ({rating}⭐)")
            factor_text = ""
            if factors:
                factor_text = f"\n\n📌 **Key Risk Factors:** " + ", ".join(factors) + "."

            response = (
                f"🔍 **Return Risk Analysis — `{r['order_id']}`**\n\n"
                f"• **Category:** {r['category']}  |  **Price:** ₹{r['price']:,.0f}  |  "
                f"**Payment:** {r['payment_method']}\n"
                f"• **Return Probability:** `{prob:.1%}`  {_risk_bar(prob)}\n"
                f"• **Risk Tier:** **{r['risk_tier']}**\n"
                f"• **Model:** {r['method']}"
                f"{factor_text}\n\n"
                f"Would you like to check the risk for another order, or is there "
                f"anything else I can help with?"
            )

    elif intent == "analyze_image":
        img = state.get("image_analysis") or {}
        if not img.get("found"):
            response = (
                "🖼️ I'd be happy to classify a product image for you! "
                "Please attach a product photo using the image uploader below."
            )
        elif not img.get("model_loaded", True):
            response = (
                "🖼️ I received your image, but the trained image classifier isn't "
                f"available yet. ({img.get('method')})"
            )
        else:
            top3_lines = "\n".join(
                f"  {i+1}. {cls} — {p:.1%}" for i, (cls, p) in enumerate(img["top3"])
            )
            response = (
                f"🖼️ **Product Image Classification**\n\n"
                f"• **Predicted Category:** **{img['predicted_class']}** "
                f"({img['confidence']:.1%} confidence)\n"
                f"• **Top-3 Predictions:**\n{top3_lines}\n"
                f"• **Model:** {img['method']}\n\n"
                f"ℹ️ *This model verifies that a product photo matches its listed "
                f"category — useful for catching mislabeled items or suspicious return claims.*"
            )

    elif intent == "order_status":
        d = state.get("order_details") or {}
        if d.get("found"):
            response = (
                f"📦 **Order Details — `{d['order_id']}`**\n\n"
                f"• **Category:** {d.get('Product_Category')}\n"
                f"• **Price:** ₹{d.get('Product_Price', 0):,.0f}\n"
                f"• **Discount:** {d.get('Discount_Applied')}%\n"
                f"• **Order Value:** ₹{d.get('Order_Value', 0):,.0f}\n"
                f"• **Payment:** {d.get('Payment_Method')}\n"
                f"• **Rating:** {d.get('Customer_Rating')}⭐\n\n"
                f"🚚 **Shipping & Tracking Information:**\n"
                f"• **Delivery Status:** `{d.get('Delivery_Status')}`\n"
                f"• **Shipping From:** {d.get('Shipping_Origin')}\n"
                f"• **Current Location:** {d.get('Current_Location')}\n"
                f"• **Estimated Delivery:** **{d.get('Estimated_Delivery')}**\n\n"
                f"📜 **Transit Journey:**\n{d.get('Transit_History')}\n\n"
                f"Would you like me to check the return risk for this order, or "
                f"help with something else?"
            )
        elif state.get("order_id"):
            response = (
                f"❓ I couldn't find order **{state.get('order_id')}** in our database. "
                f"Please verify the order ID and try again."
            )
        else:
            if kb_answer:
                response = (
                    f"📦 Here's what I found about order status:\n\n{kb_answer}\n\n"
                    f"If you'd like to check a specific order, please share the order ID "
                    f"(e.g. **ORD12345**)."
                )
            else:
                response = (
                    "📦 I can look up order details for you! Please share your order ID "
                    "(format: **ORD** followed by digits, e.g. **ORD12345**) and I'll "
                    "pull up the information."
                )

    elif intent == "greeting":
        response = (
            "👋 Hello! I'm the **Flipkart AI Customer Support Assistant**. "
            "I'm here to help you with:\n\n"
            "• 📦 **Returns & Return Policy** — eligibility, process, timelines\n"
            "• 💰 **Refunds** — status, methods, timelines\n"
            "• 🔄 **Replacements** — damaged, defective, or wrong products\n"
            "• 📋 **Order Management** — status, tracking, cancellation\n"
            "• 🚚 **Delivery** — delays, tracking, address issues\n"
            "• 💳 **Payments** — failed transactions, refund to payment method\n"
            "• 🛡️ **Warranty** — coverage, claims, protection plans\n"
            "• 🔍 **Return Risk Analysis** — predict return probability for orders\n"
            "• 🖼️ **Product Image Classification** — attach a product photo\n\n"
            "Just ask me anything, or share your order ID to get started!"
        )

    elif intent in ("return_policy", "return_request"):
        if intent == "return_request":
            prefix = "I can help you with the return process! Here's what you need to know:\n\n"
            suffix = "\n\nWould you like me to walk you through the return steps, or do you need help with something else?"
        else:
            prefix = "📋 Here's the relevant return policy information:\n\n"
            suffix = "\n\nIs there anything specific about the return policy you'd like to know more about?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        elif policy:
            response = f"{prefix}{policy}{suffix}"
        else:
            response = (
                f"{prefix}Most products on Flipkart can be returned within 7-30 days "
                f"depending on the category. Electronics have a 10-day window, clothing "
                f"has 30 days (unused, tags attached), and some items like innerwear and "
                f"digital products are non-returnable.{suffix}"
            )

    elif intent in ("refund", "refund_status", "payment_refund"):
        if intent == "refund_status":
            prefix = "💰 Let me help you with your refund status:\n\n"
            suffix = "\n\nIf you'd like to check a specific refund, please share your order ID."
        else:
            prefix = "💰 Here's the information about refunds:\n\n"
            suffix = "\n\nIs there anything else about the refund process I can clarify?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        elif policy:
            response = f"{prefix}{policy}{suffix}"
        else:
            response = (
                f"{prefix}Refund timelines depend on your payment method: "
                f"Credit/Debit Card takes 5-7 business days, UPI takes 2-4 days, "
                f"Wallet refunds are instant, and bank transfers take 7-10 days. "
                f"The refund is processed after the returned item passes quality check.{suffix}"
            )

    elif intent in ("replacement", "damaged_product", "wrong_product", "defective_product"):
        issue_map = {
            "replacement": "replacement request",
            "damaged_product": "damaged product",
            "wrong_product": "wrong product received",
            "defective_product": "defective product",
        }
        issue = issue_map.get(intent, "product issue")
        prefix = f"🔄 I'm sorry to hear about your {issue}. Let me help:\n\n"
        suffix = "\n\nWould you like me to guide you through the replacement/return process?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        elif policy:
            response = f"{prefix}{policy}{suffix}"
        else:
            response = (
                f"{prefix}For {issue}s, you can request a replacement or refund through "
                f"'My Orders' in the Flipkart app. For damaged items, please report within "
                f"48 hours with photos. Flipkart will arrange free pickup and send a "
                f"replacement within 3-5 business days.{suffix}"
            )

    elif intent == "cancel_order":
        prefix = "🚫 Here's what you need to know about order cancellation:\n\n"
        suffix = "\n\nWould you like help with anything else?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        elif policy:
            response = f"{prefix}{policy}{suffix}"
        else:
            response = (
                f"{prefix}Orders can be cancelled before they are shipped at no cost. "
                f"Go to 'My Orders', select the order, and click 'Cancel'. Once shipped, "
                f"cancellation is not possible — but you can return after delivery. "
                f"Partial cancellation is available for multi-item orders.{suffix}"
            )

    elif intent == "payment_failed":
        prefix = "💳 I understand you're having payment issues. Here's some help:\n\n"
        suffix = "\n\nIf the issue persists, please contact your bank or try a different payment method."

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        else:
            response = (
                f"{prefix}If money was deducted but the order wasn't confirmed, please wait "
                f"24-48 hours — most failed transactions are reversed automatically. If not "
                f"reversed within 5 business days, contact Flipkart support with your "
                f"transaction ID for manual resolution.{suffix}"
            )

    elif intent == "delivery_delay":
        prefix = "🚚 I understand your delivery is delayed. Here's what I can tell you:\n\n"
        suffix = "\n\nWould you like to track a specific order, or do you need further assistance?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        else:
            response = (
                f"{prefix}Delivery delays can occur due to weather, high demand, or "
                f"logistics issues. Check 'My Orders' for the latest estimated delivery "
                f"date. If the delay exceeds 3 days past the estimated date, contact "
                f"support for escalation.{suffix}"
            )

    elif intent == "order_tracking":
        d = state.get("order_details") or {}
        if d.get("found"):
            response = (
                f"📍 **Order Tracking & Delivery Status — `{d['order_id']}`**\n\n"
                f"• **Delivery Status:** `{d.get('Delivery_Status')}`\n"
                f"• **Shipping From:** {d.get('Shipping_Origin')}\n"
                f"• **Current Location:** {d.get('Current_Location')}\n"
                f"• **Estimated Delivery:** **{d.get('Estimated_Delivery')}**\n\n"
                f"📜 **Transit Journey:**\n{d.get('Transit_History')}\n\n"
                f"Would you like details on the return risk or payment method for this order?"
            )
        elif state.get("order_id"):
            response = (
                f"❓ I couldn't find tracking details for order **{state.get('order_id')}** in our database. "
                f"Please verify the order ID and try again."
            )
        else:
            if kb_answer:
                response = f"📍 Here's the general tracking information:\n\n{kb_answer}\n\nTo track a specific order, please provide the order ID (e.g. **ORD12345**)."
            else:
                response = "📍 Please provide your order ID (e.g. **ORD12345**) so I can track your delivery location and transit history."

    elif intent == "warranty":
        prefix = "🛡️ Here's the warranty information:\n\n"
        suffix = "\n\nIs there anything specific about warranty you'd like to know?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        else:
            response = (
                f"{prefix}Warranty coverage varies by product and brand. Most electronics "
                f"come with 1-year manufacturer warranty. For warranty claims, contact the "
                f"brand's authorized service center with your Flipkart invoice. Flipkart "
                f"also offers optional Extended Warranty (Complete Protection) plans.{suffix}"
            )

    elif intent == "seller_issue":
        prefix = "🏪 I'm sorry you're having issues with a seller. Here's how to resolve it:\n\n"
        suffix = "\n\nWould you like me to help with anything else?"

        if kb_answer:
            response = f"{prefix}{kb_answer}{suffix}"
        else:
            response = (
                f"{prefix}For seller issues, raise a complaint through 'My Orders' → 'Help'. "
                f"If unresolved, contact Flipkart support directly — Flipkart mediates between "
                f"you and the seller. For serious issues like counterfeit products, report "
                f"immediately for investigation.{suffix}"
            )

    elif intent == "general_support":
        if kb_answer:
            response = f"ℹ️ {kb_answer}\n\nIs there anything else I can help you with?"
        elif policy:
            response = f"ℹ️ Here's what I found:\n\n{policy}\n\nAnything else I can help with?"
        else:
            response = (
                "ℹ️ I'm here to help! I can assist with:\n\n"
                "• Returns, refunds, and replacements\n"
                "• Order status and tracking\n"
                "• Delivery issues\n"
                "• Payment problems\n"
                "• Warranty claims\n"
                "• Seller disputes\n"
                "• Account and general questions\n\n"
                "What would you like help with?"
            )

    else:
        # Unknown / low confidence fallback
        if kb_answer:
            response = f"Here's what I found that might help:\n\n{kb_answer}\n\nIs this what you were looking for?"
        else:
            response = (
                "I'd love to help! I can assist with **returns**, **refunds**, "
                "**replacements**, **orders**, **delivery**, **payments**, **warranty**, "
                "and **product issues**. Could you tell me more about what you need help with?"
            )

    # ──────────────────────────────────────────────────────────────────────
    # CONFIDENCE-BASED MODIFICATIONS
    # ──────────────────────────────────────────────────────────────────────
    if 0.4 <= confidence < 0.65 and intent not in ("greeting", "analyze_image"):
        response += (
            f"\n\n💡 *I'm not 100% sure I understood your question correctly. "
            f"Did you mean to ask about **{intent.replace('_', ' ')}**? "
            f"Feel free to rephrase if I got it wrong!*"
        )
    elif confidence < 0.4 and intent not in ("greeting", "analyze_image"):
        response = (
            "I want to make sure I help you properly! Your question could be "
            "about a few different things. Could you clarify?\n\n"
            "I can help with:\n"
            "• 📦 **Returns** — return policy, initiate a return\n"
            "• 💰 **Refunds** — refund process, status, timelines\n"
            "• 🔄 **Replacements** — damaged, wrong, or defective products\n"
            "• 📋 **Orders** — status, tracking, cancellation\n"
            "• 🚚 **Delivery** — delays, tracking, address issues\n"
            "• 💳 **Payments** — failed payments, refund methods\n"
            "• 🛡️ **Warranty** — coverage and claims\n\n"
            "Just tell me what you need help with!"
        )

    state["final_response"] = response
    return state


# ==============================================================================
# 12. FLIPKART SUPPORT AGENT — MAIN ORCHESTRATOR
# ==============================================================================
class FlipkartAgent:
    """Main orchestrator — enhanced v3 with semantic intent classification,
    multi-KB RAG, conversation memory, entity extraction, and multi-question
    support. Maintains the same public interface as v2 for app.py compatibility."""

    def __init__(self):
        print("⚡ Initializing Flipkart Agent pipeline (v3 — complete support system)...")

        # Shared embeddings model (used for both FAISS and intent classification)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # Core components
        self.memory = ConversationMemory()
        self.intent_classifier = IntentClassifier(self.embeddings)
        self.entity_extractor = EntityExtractor()
        self.question_splitter = MultiQuestionSplitter()

        # Data & models
        self.vectorstore = build_or_load_vectorstore(self.embeddings)
        self.order_db = load_order_database()
        self.risk_artifact = load_return_risk_artifact()
        self.image_artifact = load_image_classifier_artifact()

        # Build LangGraph pipeline
        self.graph = self._build_graph()
        print("⚡ Flipkart Agent v3 ready — 20 intents, 9 knowledge bases, semantic search ✅")

    # ---- graph construction -------------------------------------------------
    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("classify_intent", self._classify_intent_node)
        workflow.add_node("retrieve_knowledge",
                          lambda s: retrieve_knowledge_node(s, self.vectorstore))
        workflow.add_node("predict_risk",
                          lambda s: predict_risk_node(s, self.order_db, self.risk_artifact))
        workflow.add_node("order_details",
                          lambda s: order_details_node(s, self.order_db))
        workflow.add_node("analyze_image",
                          lambda s: analyze_image_node(s, self.image_artifact))
        workflow.add_node("generate_response", generate_response_node)

        workflow.set_entry_point("classify_intent")

        def route_by_intent(state: AgentState):
            intent = state["primary_intent"]
            # Intents that need ML model nodes
            if intent == "return_risk":
                return "predict_risk"
            elif intent == "analyze_image":
                return "analyze_image"
            elif intent in ("order_status", "order_tracking") and state.get("order_id"):
                return "order_details"
            else:
                # All other intents go through knowledge retrieval
                return "retrieve_knowledge"

        workflow.add_conditional_edges(
            "classify_intent",
            route_by_intent,
            {
                "predict_risk": "predict_risk",
                "analyze_image": "analyze_image",
                "order_details": "order_details",
                "retrieve_knowledge": "retrieve_knowledge",
            },
        )

        workflow.add_edge("retrieve_knowledge", "generate_response")
        workflow.add_edge("predict_risk", "generate_response")
        workflow.add_edge("order_details", "generate_response")
        workflow.add_edge("analyze_image", "generate_response")
        workflow.add_edge("generate_response", END)

        return workflow.compile()

    # ---- intent classification node -----------------------------------------
    def _classify_intent_node(self, state: AgentState) -> AgentState:
        """Classifies user intent using semantic similarity + patterns."""
        query = state["query"]

        # Extract entities
        entities = self.entity_extractor.extract(query, self.memory)
        state["entities"] = entities

        # Set order_id from entities
        if entities.get("order_id") and not state.get("order_id"):
            state["order_id"] = entities["order_id"]

        has_image = bool(state.get("image_bytes"))
        has_order = bool(state.get("order_id"))

        # Classify
        ranked = self.intent_classifier.classify(
            query, has_image=has_image, has_order_id=has_order, memory=self.memory
        )

        state["intents"] = ranked
        state["primary_intent"] = ranked[0][0]
        state["primary_confidence"] = ranked[0][1]

        return state

    # ---- public chat entrypoint ---------------------------------------------
    def process_query(self, user_query: str,
                      image_bytes: Optional[bytes] = None) -> str:
        """Processes a query (optionally with an attached image) through the
        graph pipeline and updates conversation memory. Supports multi-question."""

        # Resolve pronouns using conversation context
        resolved_query = self.memory.resolve_pronouns(user_query)

        # Check for multi-question
        sub_queries = self.question_splitter.split(user_query)

        if len(sub_queries) > 1:
            # Handle multiple questions
            responses = []
            for i, sq in enumerate(sub_queries, 1):
                resp = self._process_single_query(sq, image_bytes=None)
                responses.append(f"**Part {i}:** {resp}")
            combined = "\n\n---\n\n".join(responses)
            self.memory.add_turn(user_query, combined, "multi_question")
            return combined
        else:
            return self._process_single_query(resolved_query, image_bytes)

    def _process_single_query(self, user_query: str,
                               image_bytes: Optional[bytes] = None) -> str:
        """Process a single query through the LangGraph pipeline."""
        # Extract order_id from context if not in query
        order_id = None
        order_match = re.search(r"ord\d{4,6}", user_query, re.IGNORECASE)
        if order_match:
            order_id = order_match.group(0).upper()

        initial_state: AgentState = {
            "query": user_query,
            "original_query": user_query,
            "order_id": order_id,
            "image_bytes": image_bytes,
            "intents": [],
            "primary_intent": "general_support",
            "primary_confidence": 0.0,
            "entities": {},
            "policy_context": "",
            "knowledge_context": "",
            "risk_prediction": None,
            "image_analysis": None,
            "order_details": None,
            "final_response": "",
            "sub_responses": [],
        }

        final_state = self.graph.invoke(initial_state)
        response = final_state.get("final_response",
                                   "I apologize, but I couldn't process your request. "
                                   "Could you please rephrase your question?")

        self.memory.add_turn(
            user_query, response,
            final_state.get("primary_intent", "general_support"),
            final_state.get("order_id"),
            final_state.get("entities"),
        )
        return response

    # ---- direct helpers for the Streamlit dashboard (bypass chat text) -------
    def predict_order_risk(self, order_id: str) -> Dict[str, Any]:
        state: AgentState = {
            "query": f"check risk for {order_id}", "original_query": "",
            "order_id": order_id.upper(),
            "image_bytes": None, "intents": [], "primary_intent": "return_risk",
            "primary_confidence": 1.0, "entities": {},
            "policy_context": "", "knowledge_context": "",
            "risk_prediction": None, "image_analysis": None,
            "order_details": None, "final_response": "", "sub_responses": [],
        }
        state = predict_risk_node(state, self.order_db, self.risk_artifact)
        return state["risk_prediction"]

    def classify_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        state: AgentState = {
            "query": "classify image", "original_query": "",
            "order_id": None, "image_bytes": image_bytes,
            "intents": [], "primary_intent": "analyze_image",
            "primary_confidence": 1.0, "entities": {},
            "policy_context": "", "knowledge_context": "",
            "risk_prediction": None, "image_analysis": None,
            "order_details": None, "final_response": "", "sub_responses": [],
        }
        state = analyze_image_node(state, self.image_artifact)
        return state["image_analysis"]

    def search_policy(self, query: str, k: int = 3) -> List[str]:
        docs = self.vectorstore.similarity_search(query, k=k)
        return [d.page_content for d in docs]

    def get_order_database(self) -> pd.DataFrame:
        return self.order_db.copy()

    def get_status(self) -> Dict[str, Any]:
        kb_count = 0
        if os.path.isdir(KNOWLEDGE_BASE_DIR):
            kb_count = len([f for f in os.listdir(KNOWLEDGE_BASE_DIR) if f.endswith(".json")])
        return {
            "risk_model_loaded": self.risk_artifact is not None,
            "risk_model_type": (self.risk_artifact or {}).get("model_type", "Heuristic fallback"),
            "image_model_loaded": self.image_artifact is not None,
            "image_model_classes": (self.image_artifact or {}).get("class_names", DEFAULT_CLASS_NAMES),
            "num_orders": len(self.order_db),
            "policy_indexed": True,
            "knowledge_bases": kb_count,
            "intents_supported": len(INTENT_EXEMPLARS),
        }


# ==============================================================================
# 13. CLI DEMO / LOCAL TEST
# ==============================================================================
def run_part3():
    """Entry point used by run_all.py to exercise Part 3 end-to-end."""
    agent = FlipkartAgent()
    print("\n" + "=" * 70)
    print("🤖 FLIPKART INTELLIGENT SUPPORT AGENT (CLI DEMO)")
    print("=" * 70 + "\n")
    print("System status:", agent.get_status(), "\n")

    test_queries = [
        "hi there",
        "What is the return policy for clothing?",
        "Check risk for ORD12345",
        "Show details for ORD67890",
        "How long does a refund take for UPI payment?",
        "I received a damaged product, what should I do?",
        "Can I cancel my order after it's shipped?",
        "My payment failed but money was deducted",
        "Is this product under warranty?",
        "Can I return my phone and how long will the refund take?",
    ]

    for q in test_queries:
        print(f"User Query: {q}")
        reply = agent.process_query(q)
        print(f"Agent Reply:\n{reply}")
        print("-" * 60)

    return agent


if __name__ == "__main__":
    run_part3()
