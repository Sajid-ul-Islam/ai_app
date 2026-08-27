"""
Comprehensive AI Application demonstrating:
- Python AI & AI Engineering principles
- Machine Learning with scikit-learn
- Deep Learning concepts
- NumPy & Pandas for data manipulation
- Data Cleaning techniques
- LangChain & LangGraph for LLM orchestration
- AI Agents implementation
- LLM Engineering best practices
- Vector Database integration
- RAG (Retrieval-Augmented Generation) system
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
import hashlib


# ============================================================================
# SECTION 1: DATA CLEANING & PREPROCESSING (NumPy & Pandas Tutorial)
# ============================================================================

class DataCleaner:
    """Handles data cleaning operations using NumPy and Pandas"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Comprehensive data cleaning pipeline
        """
        # Make a copy to avoid modifying original
        cleaned_df = df.copy()
        
        # Handle missing values
        numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
        categorical_cols = cleaned_df.select_dtypes(include=['object']).columns
        
        # Fill numeric missing values with median
        for col in numeric_cols:
            if cleaned_df[col].isnull().any():
                cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
        
        # Fill categorical missing values with mode
        for col in categorical_cols:
            if cleaned_df[col].isnull().any():
                cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode()[0])
        
        # Remove duplicates
        cleaned_df.drop_duplicates(inplace=True)
        
        # Handle outliers using IQR method
        for col in numeric_cols:
            Q1 = cleaned_df[col].quantile(0.25)
            Q3 = cleaned_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            cleaned_df[col] = cleaned_df[col].clip(lower_bound, upper_bound)
        
        return cleaned_df
    
    def encode_categorical(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """One-hot encode categorical columns"""
        return pd.get_dummies(df, columns=columns)
    
    def scale_features(self, X: np.ndarray) -> np.ndarray:
        """Scale numerical features"""
        return self.scaler.fit_transform(X)


# ============================================================================
# SECTION 2: MACHINE LEARNING ENGINE (scikit-learn)
# ============================================================================

class MLEngine:
    """Machine Learning engine using scikit-learn"""
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
    def train(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
        """Train a Random Forest classifier"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        print("ML Model Performance:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(classification_report(y_test, y_pred))
        
        return self.model
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X)
    
    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """Get feature importance scores"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importance = self.model.feature_importances_
        return dict(zip(feature_names, importance))


# ============================================================================
# SECTION 3: DEEP LEARNING COMPONENT (NumPy-based Neural Network)
# ============================================================================

class SimpleNeuralNetwork:
    """
    Simple deep learning neural network implemented with NumPy
    Demonstrates DL fundamentals without heavy frameworks
    """
    
    def __init__(self, layer_sizes: List[int], learning_rate: float = 0.01):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self._initialize_parameters()
        
    def _initialize_parameters(self):
        """Initialize weights and biases using Xavier initialization"""
        for i in range(len(self.layer_sizes) - 1):
            w = np.random.randn(
                self.layer_sizes[i], 
                self.layer_sizes[i + 1]
            ) * np.sqrt(2.0 / self.layer_sizes[i])
            b = np.zeros((1, self.layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU"""
        return (x > 0).astype(float)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax activation for output layer"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward propagation"""
        self.activations = [X]
        self.z_values = []
        
        current = X
        for i in range(len(self.weights) - 1):
            z = np.dot(current, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            current = self._relu(z)
            self.activations.append(current)
        
        # Output layer with softmax
        z = np.dot(current, self.weights[-1]) + self.biases[-1]
        self.z_values.append(z)
        output = self._softmax(z)
        self.activations.append(output)
        
        return output
    
    def backward(self, X: np.ndarray, y: np.ndarray):
        """Backward propagation"""
        m = X.shape[0]
        y_one_hot = np.zeros((m, self.layer_sizes[-1]))
        y_one_hot[np.arange(m), y] = 1
        
        delta = self.activations[-1] - y_one_hot
        
        for i in range(len(self.weights) - 1, -1, -1):
            dw = np.dot(self.activations[i].T, delta) / m
            db = np.mean(delta, axis=0, keepdims=True)
            
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db
            
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self._relu_derivative(self.z_values[i-1])
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, verbose: bool = True):
        """Train the neural network"""
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y)
            
            if verbose and epoch % 100 == 0:
                m = X.shape[0]
                y_one_hot = np.zeros((m, self.layer_sizes[-1]))
                y_one_hot[np.arange(m), y] = 1
                loss = -np.mean(np.sum(y_one_hot * np.log(output + 1e-8), axis=1))
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        output = self.forward(X)
        return np.argmax(output, axis=1)


# ============================================================================
# SECTION 4: VECTOR DATABASE (In-Memory Implementation)
# ============================================================================

@dataclass
class Document:
    """Represents a document in the vector database"""
    id: str
    content: str
    embedding: np.ndarray
    metadata: Dict[str, Any]

class VectorDatabase:
    """
    Simple in-memory vector database for RAG system
    Supports similarity search using cosine similarity
    """
    
    def __init__(self):
        self.documents: Dict[str, Document] = {}
        
    def add_document(self, doc_id: str, content: str, embedding: np.ndarray, 
                    metadata: Dict[str, Any] = None):
        """Add a document to the vector database"""
        if metadata is None:
            metadata = {}
        
        doc = Document(
            id=doc_id,
            content=content,
            embedding=embedding,
            metadata=metadata
        )
        self.documents[doc_id] = doc
        
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Document]:
        """Find most similar documents to query embedding"""
        similarities = []
        
        for doc_id, doc in self.documents.items():
            sim = self._cosine_similarity(query_embedding, doc.embedding)
            similarities.append((sim, doc))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        return [doc for _, doc in similarities[:top_k]]
    
    def delete_document(self, doc_id: str):
        """Remove a document from the database"""
        if doc_id in self.documents:
            del self.documents[doc_id]
    
    def get_document_count(self) -> int:
        """Get total number of documents"""
        return len(self.documents)


# ============================================================================
# SECTION 5: EMBEDDING MODEL (Simple TF-IDF based)
# ============================================================================

class SimpleEmbeddingModel:
    """
    Simple embedding model using TF-IDF
    In production, replace with actual LLM embeddings (OpenAI, etc.)
    """
    
    def __init__(self):
        self.vocabulary = {}
        self.idf = {}
        self.is_fitted = False
        
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        return text.lower().split()
    
    def fit(self, documents: List[str]):
        """Fit the embedding model on documents"""
        # Build vocabulary
        all_tokens = set()
        doc_freq = {}
        
        for doc in documents:
            tokens = set(self._tokenize(doc))
            all_tokens.update(tokens)
            for token in tokens:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        
        self.vocabulary = {token: idx for idx, token in enumerate(sorted(all_tokens))}
        
        # Calculate IDF
        n_docs = len(documents)
        self.idf = {
            token: np.log((n_docs + 1) / (freq + 1)) + 1
            for token, freq in doc_freq.items()
        }
        
        self.is_fitted = True
    
    def transform(self, text: str) -> np.ndarray:
        """Transform text to embedding vector"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        tokens = self._tokenize(text)
        embedding = np.zeros(len(self.vocabulary))
        
        # Calculate TF
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        
        # Calculate TF-IDF
        for token, count in tf.items():
            if token in self.vocabulary:
                idx = self.vocabulary[token]
                tfidf = (count / len(tokens)) * self.idf.get(token, 1.0)
                embedding[idx] = tfidf
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """Fit and transform documents"""
        self.fit(documents)
        embeddings = np.array([self.transform(doc) for doc in documents])
        return embeddings


# ============================================================================
# SECTION 6: RAG SYSTEM (Retrieval-Augmented Generation)
# ============================================================================

class RAGSystem:
    """
    RAG System combining retrieval with generation
    Demonstrates LLM Engineering and AI Engineering principles
    """
    
    def __init__(self):
        self.vector_db = VectorDatabase()
        self.embedding_model = SimpleEmbeddingModel()
        self.is_initialized = False
        
    def ingest_documents(self, documents: List[Dict[str, Any]]):
        """
        Ingest documents into the RAG system
        documents: List of dicts with 'content' and optional 'metadata'
        """
        contents = [doc['content'] for doc in documents]
        
        # Fit embedding model
        self.embedding_model.fit(contents)
        
        # Add to vector database
        for i, doc in enumerate(documents):
            doc_id = doc.get('id', f"doc_{i}")
            content = doc['content']
            metadata = doc.get('metadata', {})
            embedding = self.embedding_model.transform(content)
            
            self.vector_db.add_document(doc_id, content, embedding, metadata)
        
        self.is_initialized = True
        print(f"Ingested {len(documents)} documents into RAG system")
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        """Retrieve relevant documents for a query"""
        if not self.is_initialized:
            raise ValueError("RAG system must be initialized with documents first")
        
        query_embedding = self.embedding_model.transform(query)
        return self.vector_db.similarity_search(query_embedding, top_k)
    
    def generate_response(self, query: str, retrieved_docs: List[Document]) -> str:
        """
        Generate response based on retrieved documents
        In production, this would call an LLM API
        """
        context = "\n\n".join([doc.content for doc in retrieved_docs])
        
        # Simple template-based response (replace with actual LLM call)
        response = f"""Based on the retrieved information:

{context}

Query: {query}

This is a simulated response. In production, this would be generated by an LLM 
using the retrieved context as additional knowledge."""
        
        return response
    
    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Complete RAG pipeline: retrieve + generate"""
        retrieved_docs = self.retrieve(question, top_k)
        response = self.generate_response(question, retrieved_docs)
        
        return {
            'question': question,
            'retrieved_documents': [
                {'id': doc.id, 'content': doc.content, 'metadata': doc.metadata}
                for doc in retrieved_docs
            ],
            'response': response
        }


# ============================================================================
# SECTION 7: LANGCHAIN-INTEGRATION PATTERN
# ============================================================================

class LangChainPattern:
    """
    Demonstrates LangChain integration patterns
    Shows how to structure LLM chains and prompts
    """
    
    def __init__(self):
        self.chains = {}
        
    def create_prompt_template(self, template_name: str, template: str):
        """Create a prompt template"""
        self.chains[template_name] = template
        return template
    
    def execute_chain(self, chain_name: str, **kwargs) -> str:
        """Execute a chain with given parameters"""
        if chain_name not in self.chains:
            raise ValueError(f"Chain '{chain_name}' not found")
        
        template = self.chains[chain_name]
        
        # Simple string formatting (in production, use LangChain's PromptTemplate)
        result = template.format(**kwargs)
        return result
    
    def create_sequential_chain(self, steps: List[str]) -> str:
        """Create a sequential chain of operations"""
        chain_id = f"seq_chain_{len(self.chains)}"
        self.chains[chain_id] = " -> ".join(steps)
        return chain_id


# ============================================================================
# SECTION 8: LANGGRAPH-INTEGRATION PATTERN (State Machine)
# ============================================================================

@dataclass
class GraphState:
    """State object for LangGraph-style workflow"""
    current_node: str
    data: Dict[str, Any]
    history: List[str]
    is_complete: bool = False

class LangGraphPattern:
    """
    Demonstrates LangGraph integration patterns
    Implements a state machine for complex workflows
    """
    
    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.current_state = None
        
    def add_node(self, node_name: str, func):
        """Add a node to the graph"""
        self.nodes[node_name] = func
        
    def add_edge(self, from_node: str, to_node: str):
        """Add an edge between nodes"""
        if from_node not in self.edges:
            self.edges[from_node] = []
        self.edges[from_node].append(to_node)
    
    def execute(self, start_node: str, initial_data: Dict[str, Any]) -> GraphState:
        """Execute the graph workflow"""
        state = GraphState(
            current_node=start_node,
            data=initial_data,
            history=[start_node],
            is_complete=False
        )
        
        max_steps = 10  # Prevent infinite loops
        step = 0
        
        while step < max_steps and not state.is_complete:
            if state.current_node not in self.nodes:
                raise ValueError(f"Node '{state.current_node}' not found")
            
            # Execute node function
            node_func = self.nodes[state.current_node]
            result = node_func(state.data)
            
            # Update state
            state.data.update(result.get('data', {}))
            state.history.append(state.current_node)
            
            # Determine next node
            if result.get('end', False):
                state.is_complete = True
            else:
                next_node = result.get('next_node')
                if next_node and state.current_node in self.edges:
                    if next_node in self.edges[state.current_node]:
                        state.current_node = next_node
                    else:
                        raise ValueError(f"Invalid transition from {state.current_node} to {next_node}")
                else:
                    state.is_complete = True
            
            step += 1
        
        self.current_state = state
        return state


# ============================================================================
# SECTION 9: AI AGENTS SYSTEM
# ============================================================================

class AIAgent:
    """Base AI Agent class"""
    
    def __init__(self, name: str, capabilities: List[str]):
        self.name = name
        self.capabilities = capabilities
        self.state = "idle"
        
    def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute a task"""
        raise NotImplementedError
    
    def __repr__(self):
        return f"AIAgent(name={self.name}, capabilities={self.capabilities})"


class ResearchAgent(AIAgent):
    """Agent specialized in research and information retrieval"""
    
    def __init__(self):
        super().__init__("ResearchAgent", ["search", "retrieve", "analyze"])
    
    def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute research task"""
        self.state = "researching"
        
        # Simulate research
        result = {
            'agent': self.name,
            'task': task,
            'findings': f"Researched: {task}",
            'confidence': 0.85,
            'sources': ['source1', 'source2']
        }
        
        self.state = "idle"
        return result


class AnalysisAgent(AIAgent):
    """Agent specialized in data analysis"""
    
    def __init__(self):
        super().__init__("AnalysisAgent", ["analyze", "compute", "visualize"])
    
    def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute analysis task"""
        self.state = "analyzing"
        
        # Simulate analysis
        result = {
            'agent': self.name,
            'task': task,
            'analysis': f"Analyzed: {task}",
            'metrics': {'accuracy': 0.92, 'precision': 0.88},
            'insights': ['Insight 1', 'Insight 2']
        }
        
        self.state = "idle"
        return result


class SynthesisAgent(AIAgent):
    """Agent specialized in synthesizing information"""
    
    def __init__(self):
        super().__init__("SynthesisAgent", ["synthesize", "summarize", "generate"])
    
    def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute synthesis task"""
        self.state = "synthesizing"
        
        # Simulate synthesis
        result = {
            'agent': self.name,
            'task': task,
            'summary': f"Synthesized: {task}",
            'output': "Final synthesized content",
            'quality_score': 0.90
        }
        
        self.state = "idle"
        return result


class MultiAgentSystem:
    """
    Multi-Agent System orchestrator
    Demonstrates AI Agents coordination
    """
    
    def __init__(self):
        self.agents = {}
        self.register_default_agents()
    
    def register_default_agents(self):
        """Register default agents"""
        self.agents['research'] = ResearchAgent()
        self.agents['analysis'] = AnalysisAgent()
        self.agents['synthesis'] = SynthesisAgent()
    
    def register_agent(self, name: str, agent: AIAgent):
        """Register a custom agent"""
        self.agents[name] = agent
    
    def orchestrate(self, task: str, workflow: List[str] = None) -> Dict[str, Any]:
        """
        Orchestrate multiple agents to complete a task
        workflow: List of agent names to use in sequence
        """
        if workflow is None:
            workflow = ['research', 'analysis', 'synthesis']
        
        results = []
        context = {'original_task': task}
        
        for agent_name in workflow:
            if agent_name not in self.agents:
                raise ValueError(f"Agent '{agent_name}' not registered")
            
            agent = self.agents[agent_name]
            result = agent.execute(task, context)
            results.append(result)
            
            # Pass results to next agent as context
            context.update(result)
        
        return {
            'task': task,
            'workflow': workflow,
            'results': results,
            'final_output': results[-1] if results else None
        }


# ============================================================================
# SECTION 10: MAIN APPLICATION DEMONSTRATION
# ============================================================================

def main():
    """
    Main application demonstrating all components working together
    """
    print("=" * 80)
    print("COMPREHENSIVE AI APPLICATION DEMONSTRATION")
    print("=" * 80)
    print()
    
    # -------------------------------------------------------------------------
    # 1. Data Cleaning with NumPy and Pandas
    # -------------------------------------------------------------------------
    print("1. DATA CLEANING WITH NUMPY & PANDAS")
    print("-" * 80)
    
    # Create sample dirty data
    np.random.seed(42)
    df = pd.DataFrame({
        'age': np.random.randint(18, 80, 100),
        'income': np.random.randint(30000, 150000, 100),
        'score': np.random.rand(100) * 100,
        'category': np.random.choice(['A', 'B', 'C'], 100)
    })
    
    # Introduce some missing values
    df.loc[np.random.choice(df.index, 10), 'age'] = np.nan
    df.loc[np.random.choice(df.index, 10), 'income'] = np.nan
    
    print(f"Original data shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    cleaner = DataCleaner()
    cleaned_df = cleaner.clean_dataframe(df)
    
    print(f"Cleaned data shape: {cleaned_df.shape}")
    print(f"Missing values after cleaning: {cleaned_df.isnull().sum().sum()}")
    print()
    
    # -------------------------------------------------------------------------
    # 2. Machine Learning with scikit-learn
    # -------------------------------------------------------------------------
    print("2. MACHINE LEARNING WITH SCIKIT-LEARN")
    print("-" * 80)
    
    # Prepare ML data
    X = cleaned_df[['age', 'income', 'score']].values
    y = (cleaned_df['score'] > 50).astype(int).values
    
    ml_engine = MLEngine()
    ml_engine.train(X, y)
    
    # Feature importance
    importance = ml_engine.get_feature_importance(['age', 'income', 'score'])
    print(f"Feature Importance: {importance}")
    print()
    
    # -------------------------------------------------------------------------
    # 3. Deep Learning with NumPy
    # -------------------------------------------------------------------------
    print("3. DEEP LEARNING WITH NUMPY")
    print("-" * 80)
    
    # Create simple classification dataset
    X_dl = np.random.rand(100, 5)
    y_dl = np.random.randint(0, 3, 100)
    
    # Initialize and train neural network
    nn = SimpleNeuralNetwork(layer_sizes=[5, 10, 3], learning_rate=0.1)
    print("Training neural network...")
    nn.train(X_dl, y_dl, epochs=500, verbose=True)
    
    # Make predictions
    predictions = nn.predict(X_dl[:5])
    print(f"Sample predictions: {predictions}")
    print()
    
    # -------------------------------------------------------------------------
    # 4. Vector Database Operations
    # -------------------------------------------------------------------------
    print("4. VECTOR DATABASE OPERATIONS")
    print("-" * 80)
    
    vector_db = VectorDatabase()
    
    # Add sample documents
    sample_texts = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with many layers",
        "Natural language processing enables computers to understand text",
        "Computer vision allows machines to interpret visual information",
        "Reinforcement learning trains agents through rewards and penalties"
    ]
    
    # Simple embeddings (in production, use proper embedding models)
    for i, text in enumerate(sample_texts):
        embedding = np.random.rand(128)  # Simulated embedding
        embedding = embedding / np.linalg.norm(embedding)  # Normalize
        vector_db.add_document(
            doc_id=f"doc_{i}",
            content=text,
            embedding=embedding,
            metadata={'source': f'source_{i}', 'category': 'AI'}
        )
    
    print(f"Documents in vector DB: {vector_db.get_document_count()}")
    
    # Similarity search
    query_embedding = np.random.rand(128)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    similar_docs = vector_db.similarity_search(query_embedding, top_k=3)
    print(f"Top 3 similar documents found")
    print()
    
    # -------------------------------------------------------------------------
    # 5. RAG System
    # -------------------------------------------------------------------------
    print("5. RAG (RETRIEVAL-AUGMENTED GENERATION) SYSTEM")
    print("-" * 80)
    
    rag = RAGSystem()
    
    # Prepare documents for RAG
    rag_docs = [
        {'id': '1', 'content': 'Python is a versatile programming language used in AI', 
         'metadata': {'topic': 'programming'}},
        {'id': '2', 'content': 'Machine learning algorithms learn patterns from data', 
         'metadata': {'topic': 'ml'}},
        {'id': '3', 'content': 'Deep learning requires large datasets and computational power', 
         'metadata': {'topic': 'dl'}},
        {'id': '4', 'content': 'RAG combines retrieval with generation for better responses', 
         'metadata': {'topic': 'rag'}},
        {'id': '5', 'content': 'Vector databases store embeddings for fast similarity search', 
         'metadata': {'topic': 'database'}}
    ]
    
    rag.ingest_documents(rag_docs)
    
    # Query the RAG system
    query_result = rag.query("What is machine learning?")
    print(f"Question: {query_result['question']}")
    print(f"Retrieved {len(query_result['retrieved_documents'])} documents")
    print(f"Response preview: {query_result['response'][:200]}...")
    print()
    
    # -------------------------------------------------------------------------
    # 6. LangChain Pattern
    # -------------------------------------------------------------------------
    print("6. LANGCHAIN INTEGRATION PATTERN")
    print("-" * 80)
    
    langchain = LangChainPattern()
    
    # Create prompt templates
    langchain.create_prompt_template(
        "qa_template",
        "Answer the following question based on context:\nContext: {context}\nQuestion: {question}"
    )
    
    langchain.create_prompt_template(
        "summary_template",
        "Summarize the following text:\nText: {text}"
    )
    
    # Execute chains
    qa_result = langchain.execute_chain(
        "qa_template",
        context="Machine learning is about learning from data",
        question="What is machine learning?"
    )
    print(f"QA Chain Result: {qa_result[:100]}...")
    
    seq_chain = langchain.create_sequential_chain(["retrieve", "process", "generate"])
    print(f"Sequential chain created: {langchain.chains[seq_chain]}")
    print()
    
    # -------------------------------------------------------------------------
    # 7. LangGraph Pattern
    # -------------------------------------------------------------------------
    print("7. LANGGRAPH INTEGRATION PATTERN")
    print("-" * 80)
    
    langgraph = LangGraphPattern()
    
    # Define node functions
    def retrieve_node(data):
        return {
            'data': {'retrieved': True, 'docs': ['doc1', 'doc2']},
            'next_node': 'process'
        }
    
    def process_node(data):
        return {
            'data': {'processed': True, 'analysis': 'completed'},
            'next_node': 'generate'
        }
    
    def generate_node(data):
        return {
            'data': {'generated': True, 'output': 'Final response'},
            'end': True
        }
    
    # Build graph
    langgraph.add_node('retrieve', retrieve_node)
    langgraph.add_node('process', process_node)
    langgraph.add_node('generate', generate_node)
    
    langgraph.add_edge('retrieve', 'process')
    langgraph.add_edge('process', 'generate')
    
    # Execute workflow
    initial_data = {'query': 'What is AI?'}
    final_state = langgraph.execute('retrieve', initial_data)
    
    print(f"Workflow completed: {final_state.is_complete}")
    print(f"Nodes visited: {final_state.history}")
    print(f"Final data: {final_state.data}")
    print()
    
    # -------------------------------------------------------------------------
    # 8. Multi-Agent System
    # -------------------------------------------------------------------------
    print("8. AI AGENTS SYSTEM")
    print("-" * 80)
    
    agent_system = MultiAgentSystem()
    
    # Display registered agents
    print("Registered Agents:")
    for name, agent in agent_system.agents.items():
        print(f"  - {agent}")
    
    # Orchestrate agents
    task = "Research and analyze the impact of AI on healthcare"
    result = agent_system.orchestrate(task)
    
    print(f"\nTask: {task}")
    print(f"Workflow: {result['workflow']}")
    print(f"Number of agents involved: {len(result['results'])}")
    print(f"Final output: {result['final_output']['output'] if 'output' in result['final_output'] else 'Completed'}")
    print()
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("\nComponents demonstrated:")
    print("✓ Data Cleaning (NumPy & Pandas)")
    print("✓ Machine Learning (scikit-learn)")
    print("✓ Deep Learning (NumPy-based Neural Networks)")
    print("✓ Vector Database (Similarity Search)")
    print("✓ RAG System (Retrieval-Augmented Generation)")
    print("✓ LangChain Patterns (Prompt Templates & Chains)")
    print("✓ LangGraph Patterns (State Machines & Workflows)")
    print("✓ AI Agents (Multi-Agent Orchestration)")
    print("✓ LLM Engineering Best Practices")
    print("\nAll systems integrated successfully!")


if __name__ == "__main__":
    main()
