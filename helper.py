#Loading environment variables from .env file
import warnings

from transformers import RagRetriever
warnings.filterwarnings("ignore")
import os
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

from typing import Any,List,Dict,Tuple

#Importing necessary libraries and modules
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

import numpy as np
import chromadb
from chromadb.config import Settings
import uuid

doc = Document(
    page_content="Langchain is a framework helps as to bulid applications.",
    metadata={'source':'website'}
)


# Loading the pdf file and extracting the text
class PDFLoader:
    def __init__(self):
        pass
        
    def load_pdf(self,file_path: str) -> List[Document]:
        """Function to load a PDF file and extract its text content."""
        
        pdf_path = Path(file_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")
        
        try:
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            # Add source information to metadata
            for doc in documents:
                doc.metadata['source_file'] = pdf_path.name
                doc.metadata['file_type'] = 'pdf'

            print(f"✓ Loaded {len(documents)} pages")

            return documents

        except Exception as e:
            print(f"Error loading PDF file: {e}")
            raise e


# creating chunks of the text
class TextSplitter:

    def __init__(self, chunk_size=700, chunk_overlap=100 , loaded_docs : Any = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.loaded_docs = loaded_docs

    def split_text(self,file_path=None) -> List[Document]:
        """ Spliting documents into chunks for better RAG performance"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len ,
            separators=["\n\n",'\n'," ",""]
        )

        """ Loading the pdf file from the PDFLoader class and splitting it into chunks"""
        documents = self.loaded_docs.load_pdf(file_path)
        split_docs = text_splitter.split_documents(documents)

        print(f'Split {len(documents)} documents  into {len(split_docs)} chunks')

        # Example
        if split_docs:
            print(f"\nExample chunk:")
            print(f"Content: {split_docs[0].page_content[:100]}...")
            print(f"Metadata: {split_docs[0].metadata}")

        # Compute hash once and attach to every chunk
        file_hash = hashlib.md5(open(file_path, "rb").read()).hexdigest()
        for doc in split_docs:
                doc.metadata['file_hash'] = str(file_hash)  # attach to chunks not pages

        print(f"✓ Split {len(documents)} pages into {len(split_docs)} chunks")

        return split_docs


# Converting the text into embeddings
class EmbeddingGenerator:
    def __init__(self,model_name : str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding manager

        Args:
            model_name: HuggingFace model name for sentence embeddings
        """
        self.model_name = model_name 
        self.model = None
        self.load_model()
    
    
    def load_model(self):
        """Load the sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
            print(f"✓ Loaded embedding model: {self.model_name}")
        except Exception as e:
            print(f"Error loading embedding model: {e}")

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts

        Args:
            texts: List of text strings to embed

        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not self.model:
            raise ValueError("Embedding model not loaded.")
        
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts,show_progress_bar=False)
        print(f"✓ Generated embeddings with shape: {embeddings.shape}")

        return embeddings

import hashlib
# Storing Embeddings into the Vector Database
class VectorDB:
    """Manages document embeddings in ChromaDB vector store"""

    def __init__(self,collection_name:str = "pdf_embeddings", embeddings: Any = None ,text_splitter: Any = None, persist_directory:str = "./vector_store"):
        """
           Initialize the vector store

           Args:
                collection_name: Name of the ChromaDB collection
                persist_directory: Directory to persist the vector store
        """
        self.collection_name = collection_name
        self.collection = None
        self.client = None
        self.embeddings = embeddings
        self.text_splitter = text_splitter
        self.persist_directory = persist_directory
        self.initialize_vector_store()

    def initialize_vector_store(self):
        """Initialize the chromadb cilent and collection.
           
           By using of the persist_directory we can persist the vector store on disk, so that we can use it later without re-generating the embeddings.
        """
        try:
            #create persistant chroma db client
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            #Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={'description': 'Collection of PDF document embeddings'}
            )

            print(f"Vector store initialized. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def is_file_indexed(self, file_hash: str) -> List[str]:
        """Check if a file is already indexed by its hash. Returns existing IDs."""
        existing = self.collection.get(
            where={"file_hash": file_hash}
        )
        return existing['ids']
    
    def add_documents(self, file_path=None, force=False):
        """
            Add documents to the vector store.

            Args:
                file_path: Path to the PDF file
                force: If True, re-index even if file already exists
        """
        # Get file hash before loading
        file_hash = hashlib.md5(open(file_path, "rb").read()).hexdigest()

        # Check for duplicates
        existing_ids = self.is_file_indexed(file_hash)

        if existing_ids:
            if not force:
                print(f"⚠️  File already indexed ({len(existing_ids)} chunks). Skipping.")
                print(f"   Use force=True to re-index.")
                return
            else:
                self.collection.delete(ids=existing_ids)
                print(f"🗑️  Deleted {len(existing_ids)} old chunks. Re-indexing...")

        chunks = self.text_splitter.split_text(file_path=file_path)
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embeddings.generate_embeddings(texts)

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")
        
        print(f"Adding {len(chunks)} documents to vector store...")

        #prepare data for chromadb
        ids = []
        metadatas = []
        document_texts = []
        embeddings_list = []

        for i,(doc,embedding) in enumerate(zip(chunks,embeddings)):
            #Generate unique ID for each document
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            #prepare metadata
            metadata = dict(doc.metadata)
            metadata['chunk_index']=i
            metadata['content_length']=len(doc.page_content)
            
            metadatas.append(metadata)
            document_texts.append(doc.page_content)
            embeddings_list.append(embedding.tolist())  # Convert numpy array to list for JSON serialization

        #Add to chromadb collection
        try:
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=document_texts,
                embeddings=embeddings_list
            )
            print(f"✓ Added {len(chunks)} documents to vector store.")
            print(f"Total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise
    def reset_collection(self):
        """Delete all documents and start fresh."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={'description': 'Collection of PDF document embeddings'}
        )
        print(f"✓ Collection reset. Total documents: {self.collection.count()}")


# Retrieving the relevant chunks from the vector store based on the query
class Retriever:
    """Handles retrieval of relevant document chunks from the vector store based on a query."""
    def __init__(self,vector_store: Any = None, embeddings: Any = None):
        self.vector_store = vector_store
        self.embeddings = embeddings

    def retrieve(self,query:str,top_k:int = 5,score_threshold:float = 0.2) -> List[Dict[str, Any]]:
        """Retrieve relevant document chunks based on the query.

        Args:
            query: The user query string
            top_k: Number of top results to return
            score_threshold: Minimum similarity score to consider a match
        """
        print(f'Retrieving relevant documents for query: "{query}"')
        print(f"Top K: {top_k}, Score Threshold: {score_threshold}")

        # Generating embedding for the query
        query_embedding = self.embeddings.generate_embeddings([query])[0]

        # Search in the vector store
        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],  # Convert to list for JSON serialization
                n_results=top_k
            )

            # Process the results
            retrieved_docs = []

            if results['documents'] and results['documents'][0]:
                document = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i,(doc_id,document,metadata,distance) in enumerate(zip(ids,document,metadatas,distances)):
                    similarity_score = 1 - distance  # Convert distance to similarity
                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id': doc_id,
                            'content': document,
                            'metadata': metadata,
                            'similarity_score': similarity_score,
                            'distance': distance,
                            'rank': i+ 1
                        })

                print(f"✓ Retrieved {len(retrieved_docs)} relevant documents.")
            else:
                print("No relevant documents found.")

            return retrieved_docs
        
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
                
      


# Integration with VectorDB with LLM
from langchain_groq import ChatGroq

groq_api = os.getenv('groq_api')

llm = ChatGroq(
    groq_api_key = groq_api,
    model_name="llama-3.1-8b-instant",
    temperature=0.5,
    max_tokens=1024,
)

# --- Advanced RAG Pipeline: Streaming, Citations, History, Summarization ---
import time

class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.history = []  # Store query history

    def generate_response(self, question: str, top_k: int = 5, min_score: float = 0.2, stream: bool = False, summarize: bool = False) -> Dict[str, Any]:
        # Retrieve relevant documents
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)

        if not results:
            fallback_prompt = f"""
           You are a helpful AI assistant.

           No relevant documents were retrieved for this question.

           Answer the question using your general knowledge.

           Question:{question}

            Answer:
            """

            response = llm.invoke(fallback_prompt)

            return response.content.strip()



        else:
            context = "\n\n".join([doc['content'] for doc in results])
            sources = [{
                'source': doc['metadata'].get('source_file', doc['metadata'].get('source', 'unknown')),
                'page': doc['metadata'].get('page', 'unknown'),
                'score': doc['similarity_score'],
                'preview': doc['content'][:120] + '...'
            } for doc in results]
            # Streaming answer simulation
            prompt = f"""Use the following context to answer the question concisely.\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"""
            if stream:
                print("Streaming answer:")
                for i in range(0, len(prompt), 80):
                    print(prompt[i:i+80], end='', flush=True)
                    time.sleep(0.05)
                print()
            response = self.llm.invoke([prompt.format(context=context, question=question)])
            answer = response.content

        # Add citations to answer
        citations = [f"[{i+1}] {src['source']} (page {src['page']})" for i, src in enumerate(sources)]
        answer_with_citations = answer + "\n\nCitations:\n" + "\n".join(citations) if citations else answer

        # Optionally summarize answer
        summary = None
        if summarize and answer:
            summary_prompt = f"Summarize the following answer in 2 sentences:\n{answer}"
            summary_resp = self.llm.invoke([summary_prompt])
            summary = summary_resp.content

        # Store query history
        self.history.append({
            'question': question,
            'answer': answer,
            'sources': sources,
            'summary': summary
        })

        response_data = {
            'question': question,
            'answer': answer,
            'sources': sources,
            'summary': summary,
            'history': self.history
        }

         
        return response_data['answer']
    

pdf_loader = PDFLoader()
text_splitter = TextSplitter(loaded_docs=pdf_loader)
embeddings = EmbeddingGenerator()
vector_store = VectorDB(embeddings=embeddings,text_splitter=text_splitter)
rag_retriever = Retriever(vector_store=vector_store, embeddings=embeddings)

ragchatbot = RAGPipeline(rag_retriever, llm)

if __name__ == "__main__":
    answer = ragchatbot.generate_response("who is the speech of the budget 2026-2027?")
    print(answer)