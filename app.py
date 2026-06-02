import streamlit as st
import spacy
import pandas as pd

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# UI
st.title("🧠 Named Entity Recognition (NER) App")

# Input
text = st.text_area("Enter text:")

if text:

    doc = nlp(text)

    entity_data = []

    for ent in doc.ents:
        entity_data.append({
            "Entity": ent.text,
            "Start Position": ent.start_char,
            "End Position": ent.end_char,
            "Label": ent.label_,
            "Meaning": spacy.explain(ent.label_)
        })

    st.subheader("Detected Entities")

    df = pd.DataFrame(entity_data)

    st.dataframe(df, use_container_width=True)