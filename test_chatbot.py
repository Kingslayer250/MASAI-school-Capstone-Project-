import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Ensure workspace directory is in python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from part3 import FlipkartAgent, EntityExtractor

# Define test cases for evaluation: (query, expected_intent)
TEST_CASES = [
    # Normal Questions
    ("What is the return window for clothing?", "return_policy"),
    ("How long do I have to return electronics?", "return_policy"),
    ("Are books returnable?", "return_policy"),
    ("How does the refund process work?", "refund"),
    ("How will I get my refund?", "refund"),
    ("Can I get a replacement for a defective phone?", "replacement"),
    ("What is the warranty on mobile phones?", "warranty"),
    ("How can I cancel my order?", "cancel_order"),
    ("How do I track my order?", "order_tracking"),
    ("Where is my order status?", "order_status"),
    ("How to contact customer care?", "general_support"),
    ("Can I change my delivery address?", "order_status"), # mapped to order_status/general_support
    ("What payment methods do you accept?", "general_support"), # mapped to general_support/payment
    
    # Misspelled Questions
    ("how do i return my shooes?", "return_request"),
    ("refund timline please", "refund"),
    ("can i cancel my ordr?", "cancel_order"),
    ("receved damged item", "damaged_product"),
    ("wrng product delivered", "wrong_product"),
    ("waranty period for mobile", "warranty"),
    
    # Short Questions
    ("return shoes", "return_request"),
    ("refund timeline", "refund"),
    ("cancel ORD12345", "cancel_order"),
    ("track package", "order_tracking"),
    ("defective product", "defective_product"),
    ("failed payment", "payment_failed"),
    ("warranty info", "warranty"),
    
    # Long/Detailed Questions
    ("I bought a t-shirt last week but the size is too small and I want to send it back for a larger size. How do I do that?", "return_request"),
    ("My phone is malfunctioning and the screen keeps flickering. I want to get a new piece. Can you initiate a replacement?", "replacement"),
    ("I paid for my order using my credit card but the payment was deducted and the order is still not confirmed in my app. What should I do?", "payment_failed"),
    ("I received a package today but it was crushed and the item inside is completely broken. I want to report this immediately.", "damaged_product"),
    
    # Ambiguous Questions
    ("I want to send it back because it isn't good.", "return_request"),
    ("This item is not working at all, what can I do?", "defective_product"),
    ("The delivery date was yesterday and nothing has arrived.", "delivery_delay"),
    ("Money was cut from my account but no order shows up.", "payment_failed"),
    
    # Return-Risk Questions
    ("Is ORD12345 likely to be returned?", "return_risk"),
    ("Check the return probability for order ORD67890", "return_risk"),
    ("Show risk prediction for ORD99999", "return_risk"),
    ("what is the risk for ORD11111", "return_risk"),
    
    # Questions Outside Original Return Risk Dataset (General Support, Seller, Offers, Delivery Partner)
    ("How do I complain about a seller?", "seller_issue"),
    ("The seller sent me a fake product.", "seller_issue"),
    ("What is Flipkart Plus membership?", "general_support"),
    ("Are there any bank offers today?", "general_support"),
    ("How can I earn SuperCoins?", "general_support"),
    ("Who is the delivery partner for my package?", "order_tracking"), # mapped to order_tracking or delivery
    ("My delivery attempt failed today.", "delivery_delay"),
    
    # Greetings & General queries
    ("hello, can you help me?", "greeting"),
    ("hi there", "greeting"),
    ("what can you do for me?", "greeting"),
    ("What are you?", "greeting")
]

def run_evaluation():
    print("🚀 Initializing Agent for Evaluation...")
    agent = FlipkartAgent()
    
    y_true = []
    y_pred = []
    success_count = 0
    total_test_cases = len(TEST_CASES)
    
    print(f"\n📊 Evaluating Intent Classification ({total_test_cases} test cases)...")
    
    for query, expected in TEST_CASES:
        # Run through the intent classifier node to get primary intent
        # Create a mock AgentState
        has_order = "ORD" in query.upper()
        
        ranked = agent.intent_classifier.classify(
            query, 
            has_image=False, 
            has_order_id=has_order, 
            memory=None
        )
        
        pred = ranked[0][0]
        confidence = ranked[0][1]
        
        y_true.append(expected)
        y_pred.append(pred)
        
        # Consider a match successful if it matches the expected intent
        is_correct = (pred == expected)
        if is_correct:
            success_count += 1

    # Calculate overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Sklearn metrics for intent categories
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Calculate Unknown-Query Rate (queries classified as 'general' or fallback with confidence < 0.4)
    unknown_count = sum(1 for p in y_pred if p == 'general_support' or p == 'general')
    unknown_rate = unknown_count / total_test_cases
    
    print("\n" + "=" * 50)
    print("📈 EVALUATION METRICS REPORT")
    print("=" * 50)
    print(f"Total Test Cases:       {total_test_cases}")
    print(f"Classification Accuracy: {accuracy:.2%}")
    print(f"Weighted Precision:     {precision:.4f}")
    print(f"Weighted Recall:        {recall:.4f}")
    print(f"Weighted F1-Score:      {f1:.4f}")
    print(f"Unknown-Query Rate:     {unknown_rate:.2%}")
    print("=" * 50)
    
    # ──────────────────────────────────────────────────────────────────────
    # CONTEXT MAINTENANCE TESTS
    # ──────────────────────────────────────────────────────────────────────
    print("\n🔄 Testing Conversation Context & Pronoun Resolution...")
    agent.memory.clear()
    
    # Turn 1: Specific query
    print("Turn 1 - User: 'Can I return my shoes?'")
    resp1 = agent.process_query("Can I return my shoes?")
    print(f"Turn 1 - Agent: {resp1[:100]}...")
    
    # Turn 2: Pronoun reference
    print("Turn 2 - User: 'They arrived yesterday.'")
    resp2 = agent.process_query("They arrived yesterday.")
    print(f"Turn 2 - Agent: {resp2[:100]}...")
    
    # Verification: Did the agent resolve "They" to "Shoes" and yesterday context?
    context_ok = "product=Shoes" in agent.memory.resolve_pronouns("They arrived yesterday.")
    print(f"Memory Check: {agent.memory.tracked_entities}")
    print(f"Resolved Turn 2 query: '{agent.memory.resolve_pronouns('They arrived yesterday.')}'")
    if context_ok:
        print("✅ Context Test: PASSED (Successfully tracked 'Shoes' category across turns!)")
    else:
        print("⚠️ Context Test: FAILED to track product category in entities.")

    # ──────────────────────────────────────────────────────────────────────
    # MULTI-QUESTION TESTS
    # ──────────────────────────────────────────────────────────────────────
    print("\n🔗 Testing Multi-Question Handling...")
    multi_query = "Can I return my phone and how long will my refund take?"
    print(f"User: '{multi_query}'")
    multi_resp = agent.process_query(multi_query)
    print(f"Agent:\n{multi_resp}")
    
    has_part1 = "Part 1" in multi_resp
    has_part2 = "Part 2" in multi_resp
    if has_part1 and has_part2:
        print("✅ Multi-Question Test: PASSED (Successfully split query and answered both parts!)")
    else:
        print("❌ Multi-Question Test: FAILED to split compound query.")
        
    # Write metrics summary to a text file
    with open(os.path.join(BASE_DIR, "evaluation_metrics.txt"), "w") as f:
        f.write("FLIPKART CHATBOT EVALUATION METRICS\n")
        f.write("===================================\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"Unknown-Query Rate: {unknown_rate:.4f}\n")
        f.write(f"Context Maintenance: {'PASSED' if context_ok else 'FAILED'}\n")
        f.write(f"Multi-Question Handling: {'PASSED' if (has_part1 and has_part2) else 'FAILED'}\n")

if __name__ == "__main__":
    run_evaluation()
