import os
import json
import faiss
import numpy as np
import streamlit as st
from openai import AzureOpenAI

# -------------------------
# CONFIG
# -------------------------

# -------------------------
# LOAD TICKETS
# -------------------------
with open("ticket.json", "r") as f:
    tickets = json.load(f)

# -------------------------
# BUILD / LOAD VECTOR DB
# -------------------------
def build_or_load_index():
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        index = faiss.read_index(INDEX_FILE)
        with open(META_FILE, "r") as f:
            metadata = json.load(f)
        return index, metadata

    documents = []
    metadata = []

    for t in tickets:
        doc = f"""
Issue: {t['issue_summary']}
Description: {t['detailed_description']}
Root Cause: {t['root_cause']}
Workaround: {t['workaround']}
L1 Instructions: {t['l1_instructions']}
Long-term Fix: {t['long_term_fix']}
Application: {t['application']}
Category: {t['category']}
"""
        documents.append(doc.strip())
        metadata.append(t)

    embeddings = []
    for d in documents:
        emb = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=d
        ).data[0].embedding
        embeddings.append(emb)

    embeddings_np = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings_np.shape[1])
    index.add(embeddings_np)

    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    return index, metadata

index, metadata = build_or_load_index()

# -------------------------
# SEARCH WITH CONFIDENCE
# -------------------------
def search_tickets(query, category=None, top_k=3):
    query_emb = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    ).data[0].embedding

    q_np = np.array([query_emb]).astype("float32")
    distances, indices = index.search(q_np, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        ticket = metadata[idx]

        if category and ticket["category"] != category:
            continue

        confidence = round(1 / (1 + dist), 2)
        ticket_with_score = ticket.copy()
        ticket_with_score["confidence"] = confidence

        results.append(ticket_with_score)

    return results

# -------------------------
# RAG RESPONSE
# -------------------------
def generate_response(query, category):
    results = search_tickets(query, category)

    if not results:
        return "❌ No matching tickets found.", []

    context = ""
    for r in results:
        context += f"""
Ticket ID: {r['ticket_id']}
Issue: {r['issue_summary']}
Root Cause: {r['root_cause']}
Workaround: {r['workaround']}
L1 Instructions: {r['l1_instructions']}
Long-term Fix: {r['long_term_fix']}
Confidence: {r['confidence']}
---
"""

    prompt = f"""
User Issue:
{query}

Using the ticket history below, provide:
1. Likely Root Cause
2. Immediate Workaround
3. Step-by-step L1 Instructions
4. Long-term Resolution

Ticket History:
{context}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are an experienced L1/L2 IT Support Assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content, results

# -------------------------
# STREAMLIT UI
# -------------------------
st.set_page_config(page_title="IT Ticket RAG System", layout="wide")

st.title("🛠️ IT Support RAG System")
st.write("Search past tickets and get AI-powered L1/L2 recommendations")

query = st.text_input("Describe the issue you are facing")

categories = sorted(set(t["category"] for t in tickets))
category = st.selectbox("Filter by Category (Optional)", ["All"] + categories)

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter an issue description.")
    else:
        selected_category = None if category == "All" else category

        answer, previous_tickets = generate_response(query, selected_category)

        # AI Answer
        st.markdown("## 🤖 AI Recommendation")
        st.write(answer)

        # Previous Tickets
        st.markdown("## 📂 Previous Similar Tickets (For Reference)")

        if not previous_tickets:
            st.info("No similar historical tickets found.")
        else:
            for t in previous_tickets:
                with st.expander(
                    f"{t['ticket_id']} | {t['issue_summary']} | Confidence: {t['confidence']}"
                ):
                    st.write(f"**Application:** {t['application']}")
                    st.write(f"**Category:** {t['category']}")
                    st.write(f"**Root Cause:** {t['root_cause']}")
                    st.write(f"**Workaround:** {t['workaround']}")
                    st.write(f"**L1 Instructions:** {t['l1_instructions']}")
                    st.write(f"**Long-term Fix:** {t['long_term_fix']}")

