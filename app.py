import streamlit as st
from src.rag_chain import ask_lingoguide, chain  # Import from previous file

st.set_page_config(page_title="LingoGuide", page_icon="🧳", layout="wide")

st.title("🧳 LingoGuide")
st.subheader("Your AI Travel Companion around the world")

st.markdown("Ask anything about **Japan, India, Thailand, Malaysia, Singapore, Vietnam, Indonesia, Philippines, South Korea, Australia** in any language!")

# Language note
st.info("💡 You can ask in English, Hindi, Japanese, Thai, etc. — It will reply in the same language.")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask your travel question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke(prompt)   # Using the chain directly
            st.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("About LingoGuide")
    st.write("Pure RAG-based Travel Assistant")
    st.write("✅ Grounded in real country data")
    st.write("✅ Supports multiple languages")
    st.write("✅ 10 Countries")
    
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()