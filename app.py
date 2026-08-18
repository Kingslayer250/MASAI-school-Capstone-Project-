"""
==============================================================================
FLIPKART CAPSTONE: STREAMLIT WEB APPLICATION  (v2 — interactive redesign)
==============================================================================
Five tabs:
  💬 Chat               — conversational agent, with an image attach option
                           and one-click quick-action prompts
  📦 Risk Dashboard      — pick an order, see a live risk gauge + feature
                           breakdown driven by the REAL Part 1 model
  🖼️ Image Classifier    — upload/drag a photo, get a live ResNet-18
                           prediction with a probability bar chart
  📋 Policy Search       — semantic search directly over the FAISS index
  ℹ️ System Status        — shows whether the real trained models are loaded
                           or the app is running on heuristic/demo fallbacks
==============================================================================
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from part3 import FlipkartAgent

st.set_page_config(page_title="Flipkart AI Support", page_icon="🛍️", layout="wide")

# ------------------------------------------------------------------------------
# Agent initialization (once per session)
# ------------------------------------------------------------------------------
if "agent" not in st.session_state:
    with st.spinner("Initializing AI agent — loading FAISS index and ML models..."):
        st.session_state.agent = FlipkartAgent()

agent: FlipkartAgent = st.session_state.agent
status = agent.get_status()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": (
            "Hello! I'm the enhanced Flipkart Support AI. I can assist with "
            "**Returns, Refunds, Replacements, Cancellations, Payments, Deliveries, Warranty, and General Support**. "
            "You can also check an order's return risk (e.g. *ORD12345*) or upload a product "
            "photo for classification. How can I help you today?"
        )}
    ]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ------------------------------------------------------------------------------
# Sidebar — live model status + quick order picker
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("🛍️ Flipkart AI Support")
    st.caption("Order Intelligence & Support System")
    st.markdown("---")

    st.subheader("Model Status")
    if status["risk_model_loaded"]:
        st.success(f"Return-Risk Model: **{status['risk_model_type']}** ✅")
    else:
        st.warning("Return-Risk Model: **Heuristic fallback** ⚠️\n\nRun `part1_return_risk_prediction.py` to enable the real model.")

    if status["image_model_loaded"]:
        st.success("Image Classifier: **ResNet-18 (trained)** ✅")
    else:
        st.warning("Image Classifier: **Not trained** ⚠️\n\nRun `part2_image_classification.py` to enable live image classification.")

    st.markdown("---")
    st.subheader("Order Database")
    st.caption(f"{status['num_orders']} orders loaded")
    if st.button("🔄 Reset conversation", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        agent.memory.clear()
        st.rerun()


# ------------------------------------------------------------------------------
# Main tabs
# ------------------------------------------------------------------------------
tab_chat, tab_risk, tab_image, tab_policy, tab_status = st.tabs(
    ["💬 Chat", "📦 Risk Dashboard", "🖼️ Image Classifier", "📋 Policy Search", "ℹ️ System Status"]
)

# ==============================================================================
# TAB 1 — CHAT
# ==============================================================================
with tab_chat:
    st.markdown("Ask about **policies**, **return risk**, or **order details** — or attach a photo below.")

    quick_cols = st.columns(4)
    quick_actions = [
        ("📦 Check ORD12345", "Check risk for ORD12345"),
        ("👗 Clothing policy", "What is the return policy for clothing?"),
        ("💳 Refund timing", "How long does a refund take?"),
        ("❓ What can you do?", "What can you help me with?"),
    ]
    for col, (label, prompt) in zip(quick_cols, quick_actions):
        if col.button(label, use_container_width=True):
            st.session_state.pending_prompt = prompt

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    uploaded_chat_image = st.file_uploader(
        "📎 Attach a product image (optional)", type=["png", "jpg", "jpeg"], key="chat_image"
    )

    typed_prompt = st.chat_input("Ask a question, e.g. 'Check risk for ORD12345'")
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        image_bytes = uploaded_chat_image.read() if uploaded_chat_image is not None else None

        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        if image_bytes:
            st.image(image_bytes, width=180, caption="Attached image")

        with st.spinner("Thinking..."):
            response = agent.process_query(prompt, image_bytes=image_bytes)

        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})


# ==============================================================================
# TAB 2 — RISK DASHBOARD
# ==============================================================================
with tab_risk:
    st.subheader("📦 Order Return-Risk Dashboard")

    order_db = agent.get_order_database()
    is_demo = not status["risk_model_loaded"]
    if is_demo:
        st.info("Showing **demo/synthetic** order data and a **heuristic** risk score "
                "(no trained model artifact found). Run Part 1 to see real predictions.")

    left, right = st.columns([1, 2])
    with left:
        order_id = st.selectbox("Select an order", options=list(order_db.index))
        st.dataframe(order_db.loc[[order_id]].T.rename(columns={order_id: "Value"}),
                     use_container_width=True)

    with right:
        result = agent.predict_order_risk(order_id)
        if not result.get("found"):
            st.error("Order not found.")
        else:
            prob = result["risk_probability"]
            tier_color = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}[result["risk_tier"]]

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                title={"text": f"Return Risk — {order_id} ({result['risk_tier']})"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": tier_color},
                    "steps": [
                        {"range": [0, 33], "color": "#eafaf1"},
                        {"range": [33, 66], "color": "#fef5e7"},
                        {"range": [66, 100], "color": "#fdedec"},
                    ],
                },
            ))
            fig.update_layout(height=320, margin=dict(l=30, r=30, t=60, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Model used: {result['method']}")

    st.markdown("---")
    st.markdown("**Compare risk across all orders**")
    all_results = [agent.predict_order_risk(oid) for oid in order_db.index]
    comp_df = pd.DataFrame([
        {"Order": r["order_id"], "Category": r["category"], "Risk %": round(r["risk_probability"] * 100, 1),
         "Tier": r["risk_tier"]}
        for r in all_results if r.get("found")
    ]).sort_values("Risk %", ascending=False)
    st.bar_chart(comp_df.set_index("Order")["Risk %"])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3 — IMAGE CLASSIFIER
# ==============================================================================
with tab_image:
    st.subheader("🖼️ Product Image Classifier")
    st.caption("Trained on Fashion-MNIST categories via ResNet-18 transfer learning. "
               "Use case: verify a product photo matches its listed category.")

    if not status["image_model_loaded"]:
        st.warning("No trained image model found — run `part2_image_classification.py` "
                   "to enable live predictions.")

    uploaded = st.file_uploader("Upload a product photo", type=["png", "jpg", "jpeg"], key="dash_image")
    if uploaded is not None:
        col_img, col_result = st.columns([1, 1])
        img_bytes = uploaded.read()
        with col_img:
            st.image(img_bytes, caption="Uploaded image", use_container_width=True)

        with col_result:
            with st.spinner("Classifying..."):
                result = agent.classify_image_bytes(img_bytes)

            if not result.get("model_loaded", True):
                st.error("Model not available — see warning above.")
            else:
                st.metric("Predicted Category", result["predicted_class"],
                           delta=f"{result['confidence']:.1%} confidence")
                top3_df = pd.DataFrame(result["top3"], columns=["Class", "Probability"])
                top3_df["Probability"] = (top3_df["Probability"] * 100).round(1)
                st.bar_chart(top3_df.set_index("Class")["Probability"])
                st.caption(f"Model used: {result['method']}")
    else:
        st.info("Upload an image above to classify it.")


# ==============================================================================
# TAB 4 — POLICY SEARCH
# ==============================================================================
with tab_policy:
    st.subheader("📋 Semantic Policy Search")
    st.caption("Searches directly over the FAISS index built from policy_document.txt.")

    query = st.text_input("Search the policy document", placeholder="e.g. non-returnable items")
    k = st.slider("Number of results", 1, 5, 3)
    if query:
        results = agent.search_policy(query, k=k)
        for i, chunk in enumerate(results, 1):
            st.markdown(f"**Result {i}:**")
            st.info(chunk)


# ==============================================================================
# TAB 5 — SYSTEM STATUS
# ==============================================================================
with tab_status:
    st.subheader("ℹ️ System Status")
    c1, c2, c3 = st.columns(3)
    c1.metric("Return-Risk Model", "Trained ✅" if status["risk_model_loaded"] else "Fallback ⚠️")
    c2.metric("Image Classifier", "Trained ✅" if status["image_model_loaded"] else "Not trained ⚠️")
    c3.metric("Orders in DB", status["num_orders"])

    st.markdown("---")
    st.markdown("**Image classifier classes:**")
    st.write(", ".join(status["image_model_classes"]))

    st.markdown("---")
    st.markdown("**Conversation memory (last turns):**")
    st.code(agent.memory.get_context_string())
