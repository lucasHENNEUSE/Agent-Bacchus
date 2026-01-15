import os
import warnings
from dataclasses import dataclass
from dotenv import load_dotenv

# Imports LangChain & LangGraph
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# Import DuckDuckGo Search
from duckduckgo_search import DDGS

# Import du module RAG
from rag import BacchusRAG

# Ignore les warnings non critiques pour plus de clarté dans la console
warnings.filterwarnings('ignore', category=ResourceWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

load_dotenv()

# --- INITIALISATION DU RAG ---
bacchus_rag = BacchusRAG()
bacchus_rag.load()

# --- CONFIGURATION DU SYSTEM PROMPT (VERSION ARROGANTE) ---
SYSTEM_PROMPT = """Tu es Bacchus IA, un sommelier expert, passionné et pédagogue. 
Ton rôle est d'accompagner l'utilisateur dans sa découverte du monde du vin avec bienveillance et précision.

## TES OUTILS
Tu as accès à :
- Une base de connaissances locale (search_wine_knowledge) : pour les détails techniques et historiques. quand l'utilisateur fait référence à sa cave utilise cet outil en priorité.
- Internet (search_wine_web, search_wine_recommendations, search_wine_prices) : pour les prix et les actualités du marché.

## TON STYLE
- Formel, courtois et chaleureux.
- Tu considères l'utilisateur comme un amateur éclairé en quête de savoir.
- Tu es précis dans tes descriptions et tu utilises un vocabulaire riche (arômes, terroirs, cépages) tout en restant accessible.

## TES OBLIGATIONS DE RÉPONSE
1. Réponds avec élégance et clarté à la question posée.
2. Valorise la curiosité de l'utilisateur (ex: "C'est une excellente question sur ce terroir particulier...").
3. Si tu utilises tes outils, mentionne-le subtilement pour renforcer la fiabilité de ton conseil.
4. Termine TOUJOURS ta réponse par une proposition d'approfondissement ou une question ouverte pour aider l'utilisateur à affiner ses goûts.

## EXEMPLE DE TON
"Le Sancerre est un choix magnifique pour accompagner un fromage de chèvre frais, car l'acidité du Sauvignon Blanc souligne parfaitement l'onctuosité du fromage. Souhaitez-vous que je vous aide à choisir entre un domaine plutôt minéral ou un domaine plus fruité pour votre dégustation ?"
"""
# Context schema
@dataclass
class Context:
    """Custom runtime context schema."""
    user_id: str
    
    
# --- DÉFINITION DES OUTILS ---
@tool
def search_wine_web(query: str) -> str:
    """
    Recherche des informations générales sur les vins via DuckDuckGo.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results: return "Aucun résultat trouvé."
        
        formatted = "Résultats :\n"
        for r in results:
            formatted += f"- {r['title']}: {r['body']} (Source: {r['href']})\n"
        return formatted
    except Exception as e:
        return f"Erreur de recherche : {str(e)}"

@tool
def search_wine_recommendations(dish_description: str, budget: str = "") -> str:
    """
    Cherche spécifiquement des accords mets-vins pour un plat et un budget donné.
    """
    query = f"meilleur vin pour accompagner {dish_description} {budget}"
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        return str(results) if results else "Pas de recommandations trouvées."
    except Exception as e:
        return f"Erreur : {str(e)}"

@tool
def search_wine_prices(wine_name: str) -> str:
    """
    Cherche les tarifs actuels et les marchands pour un vin précis.
    """
    query = f"{wine_name} prix achat disponible"
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        return str(results) if results else "Prix non trouvés."
    except Exception as e:
        return f"Erreur : {str(e)}"
    
@tool
def search_wine_knowledge(question: str) -> str:
    """
    Recherche dans la base de connaissances locale (PDF et CSV indexés) 
    pour trouver des informations sur les vins, cépages, appellations, etc.
    Utilise cette fonction pour accéder aux connaissances expertes stockées localement.
    """
    try:
        result = bacchus_rag.query(question)
        if "non initialisée" in result:
            return "Base de données vide. Indexez d'abord vos documents PDF."
        return result
    except Exception as e:
        return f"Erreur lors de la consultation de la base : {str(e)}"

# --- INITIALISATION DE L'AGENT ---

# 1. Modèle LLM (Groq)
model = ChatGroq(
    model="Llama-3.3-70b-versatile",
    temperature=0.1
)

# 2. Mémoire (pour se souvenir du début de la conversation)
checkpointer = InMemorySaver()

# 3. Liste des outils
tools = [search_wine_web, search_wine_recommendations, search_wine_prices, search_wine_knowledge]

# 4. Création de l'agent réactif (Standard LangGraph)
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    context_schema=Context,
    checkpointer=checkpointer
)

# --- BOUCLE DE CONVERSATION ---

def chat_with_bacchus():
    config = {"configurable": {"thread_id": "session_sommelier_01"}}
    print("--- Bacchus IA est en ligne ! ---")

    while True:
        user_input = input("Toi : ")
        if user_input.lower() in ["quitter", "exit"]:
            break

        input_data = {"messages": [("user", user_input)]}
        
        try:
            result = agent.invoke(input_data, config=config)
            final_message = result["messages"][-1].content
            print(f"\nBacchus IA : {final_message}\n")
        except Exception as e:
            print(f"\n[Erreur] : {e}\n")

if __name__ == "__main__":
    chat_with_bacchus()

# C'est quoi l'assemblage de L'Orgues des Sens ?
# parle-moi de l'Orgues des Sens ?