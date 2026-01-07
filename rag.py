import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Configuration des chemins
DATA_PATH = "./data"
DB_PATH = "./db_bacchus"

class BacchusRAG:
    def __init__(self):
        # Utilisation d'un modèle d'embeddings gratuit qui tourne en local
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = None

    def ingest(self):
        """Lit les PDF et crée la base de données locale."""
        if not os.path.exists(DATA_PATH):
            os.makedirs(DATA_PATH)
            return "Dossier /data créé. Ajoutez vos PDF."

        loader = DirectoryLoader(DATA_PATH, glob="./*.pdf", loader_cls=PyPDFLoader)
        documents = loader.load()
        
        if not documents:
            return "Aucun document trouvé dans /data."

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)

        self.vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=self.embeddings,
            persist_directory=DB_PATH
        )
        return f"Indexation terminée : {len(splits)} segments enregistrés."

    def load(self):
        """Charge la base de données existante depuis le disque."""
        if os.path.exists(DB_PATH):
            self.vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=self.embeddings)
            return True
        return False

    def query(self, text):
        """Cherche les informations pertinentes."""
        if not self.vectorstore:
            self.load()
        
        if self.vectorstore:
            # On récupère les 3 segments les plus proches
            docs = self.vectorstore.similarity_search(text, k=3)
            return "\n---\n".join([d.page_content for d in docs])
        return "Base de données non initialisée."

# Petit test rapide si on lance le fichier directement
if __name__ == "__main__":
    rag = BacchusRAG()
    print("Ingestion des documents...")
    print(rag.ingest())