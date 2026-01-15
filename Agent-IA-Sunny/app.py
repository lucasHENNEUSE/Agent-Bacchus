import streamlit as st
from agent_vins import agent  # On importe l'agent configuré

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Bacchus IA - Sommelier", 
    page_icon="🍷",
    layout="centered"
)

# Style CSS pour l'élégance "Sommelier" et correction de la visibilité du texte
st.markdown("""
    <style>
    .stApp { background-color: #fdfaf6; color: #4A0E0E; }
    .stChatMessage { border-radius: 15px; border: 1px solid #e0d5c1; color: #4A0E0E; }
    /* Force la couleur du texte pour tous les paragraphes et éléments de texte */
    .stMarkdown p, .stChatMessage p { color: #4A0E0E !important; }
    h1 { color: #4A0E0E !important; font-family: 'Georgia', serif; }
    .stButton>button { background-color: #4A0E0E; color: white; }
    </style>
    """, unsafe_allow_html=True)

st.title(" Bacchus IA")
st.markdown("*L'expertise d'une cave de prestige à votre service.*")

# --- GESTION DE L'HISTORIQUE ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bienvenue dans ma cave. Comment puis-je vous accompagner dans votre dégustation aujourd'hui ?"}
    ]

# Affichage des messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- INTERACTION ---
if prompt := st.chat_input("Posez votre question à Bacchus..."):
    # 1. Afficher le message utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Réponse de l'agent
    with st.chat_message("assistant"):
        with st.spinner("Bacchus consulte ses registres..."):
            try:
                # Configuration pour la mémoire LangGraph
                config = {"configurable": {"thread_id": "streamlit_session_01"}}
                
                # Appel de l'agent importé
                input_data = {"messages": [("user", prompt)]}
                result = agent.invoke(input_data, config=config)
                
                response = result["messages"][-1].content
                st.markdown(response)
                
                # Sauvegarde dans l'historique
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"Une erreur est survenue lors de la dégustation : {e}")

# Barre latérale (Sidebar)
with st.sidebar:
    st.header("Cave Virtuelle")
    st.image("https://images.unsplash.com/photo-1506377247377-2a5b3b417ebb?auto=format&fit=crop&w=400") # Image d'ambiance vin
    st.write("Cet agent utilise Groq (Llama 3) et une base de connaissances RAG pour vous conseiller.")
    if st.button("Réinitialiser la conversation"):
        st.session_state.messages = []
        st.rerun()