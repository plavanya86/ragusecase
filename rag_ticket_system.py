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
        confidence = round(1 / (1 + dist), 2)

        if confidence < 0.40:
            continue

        ticket = metadata[idx]

        if category and ticket["category"] != category:
            continue

        ticket_with_score = ticket.copy()
        ticket_with_score["confidence"] = confidence
        results.append(ticket_with_score)

    return results

# -------------------------
# RAG RESPONSE (SAFE + DETAILED)
# -------------------------
def generate_response(query, category):
    results = search_tickets(query, category)

    if not results:
        return (
            "❌ I don’t have sufficient historical data to answer this issue.\n\n"
            "Please verify the issue details or raise a new ticket.",
            []
        )

    context = ""
    for r in results:
        context += f"""
Ticket ID: {r['ticket_id']}
Issue: {r['issue_summary']}
Description: {r['detailed_description']}
Root Cause: {r['root_cause']}
Workaround: {r['workaround']}
L1 Instructions: {r['l1_instructions']}
Long-term Fix: {r['long_term_fix']}
Confidence: {r['confidence']}
---
"""

    SYSTEM_PROMPT = """
You are an IT Support RAG Assistant.

Rules:
- Answer ONLY using the provided ticket data
- Do NOT add assumptions or new information
- If information is missing, say:
  "I don’t have enough information to answer this."
- Avoid speculative words like likely, probably, might
"""

    USER_PROMPT = f"""
User Issue:
{query}

Ticket History:
{context}

Instructions:
- Use ONLY the information present in the ticket history
- You MAY rephrase and elaborate using the same data
- Combine details from multiple tickets if relevant
- Do NOT introduce new causes or steps

Provide a detailed response with clear sections:

Root Cause:
Explain clearly using ticket data.

Immediate Workaround:
Explain what to do and why it helps.

Step-by-step L1 Instructions:
Provide numbered steps with clarity.

Long-term Resolution:
Explain the permanent fix based on historical tickets.
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT}
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content.strip()

    hallucination_words = ["likely", "probably", "might", "assumed", "typically"]
    if any(word in answer.lower() for word in hallucination_words):
        return (
            "❌ I don’t have confirmed information for this issue based on past tickets.",
            results
        )

    return answer, results

# -------------------------
# STREAMLIT UI
# -------------------------
st.image("images/hcltech-new-logo.svg", width=90)

st.title("🛠️ ITAssist Pro")
st.write("Search historical tickets and get safe L1/L2 guidance")

query = st.text_input("Describe the issue you are facing")

categories = sorted(set(t["category"] for t in tickets))
category = st.selectbox("Filter by Category (Optional)", ["All"] + categories)

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter an issue description.")
    else:
        selected_category = None if category == "All" else category

        answer, previous_tickets = generate_response(query, selected_category)

        st.markdown("## 🤖 InsightEngine – Detailed Resolution")
        st.write(answer)

        st.markdown("## 📂 Previous Similar Tickets")

        if not previous_tickets:
            st.info("No similar historical tickets found.")
        else:
            for t in previous_tickets:
                with st.expander(
                    f"{t['ticket_id']} | {t['issue_summary']} | Confidence: {t['confidence']}"
                ):
                    st.write(f"**Application:** {t['application']}")
                    st.write(f"**Category:** {t['category']}")
                    st.write(f"**Description:** {t['detailed_description']}")
                    st.write(f"**Root Cause:** {t['root_cause']}")
                    st.write(f"**Workaround:** {t['workaround']}")
                    st.write(f"**L1 Instructions:** {t['l1_instructions']}")
                    st.write(f"**Long-term Fix:** {t['long_term_fix']}")

