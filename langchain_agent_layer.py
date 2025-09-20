
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, AsyncIterator, Callable
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import logging
from contextlib import asynccontextmanager

from langchain.schema.runnable import Runnable, RunnableConfig
from langchain.schema.retriever import BaseRetriever
from langchain.schema.language_model import BaseLanguageModel
from langchain.callbacks.manager import AsyncCallbackManager
from langchain.callbacks.base import AsyncCallbackHandler
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain.chains.base import Chain
from langchain.memory.buffer import ConversationBufferMemory
from langchain.tools import BaseTool


class LLMProvider(Enum):
    """Supported LLM providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    HUGGINGFACE = "huggingface"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"


class AgentType(Enum):
    """Supported agent types"""
    CONVERSATIONAL = "conversational"
    RETRIEVAL_QA = "retrieval_qa"
    TOOL_USING = "tool_using"
    PLANNING = "planning"
    REACTIVE = "reactive"


@dataclass
class AgentConfig:
    """Configuration for agent initialization"""
    name: str
    agent_type: AgentType
    llm_provider: LLMProvider
    llm_config: Dict[str, Any] = field(default_factory=dict)
    memory_config: Dict[str, Any] = field(default_factory=dict)
    retriever_config: Optional[Dict[str, Any]] = None
    tools: List[BaseTool] = field(default_factory=list)
    callbacks: List[AsyncCallbackHandler] = field(default_factory=list)
    system_message: Optional[str] = None
    max_iterations: int = 10
    verbose: bool = False


class BaseAgentCallback(AsyncCallbackHandler):
    """Base callback handler for agent events"""

    async def on_agent_start(self, agent_name: str, **kwargs) -> None:
        """Called when agent starts"""
        pass

    async def on_agent_finish(self, agent_name: str, result: Any, **kwargs) -> None:
        """Called when agent finishes"""
        pass

    async def on_agent_error(self, agent_name: str, error: Exception, **kwargs) -> None:
        """Called when agent encounters an error"""
        pass

    async def on_tool_start(self, tool_name: str, inputs: Dict[str, Any], **kwargs) -> None:
        """Called when a tool starts executing"""
        pass

    async def on_tool_end(self, tool_name: str, output: Any, **kwargs) -> None:
        """Called when a tool finishes executing"""
        pass


class LLMManager:
    """Manages different LLM providers and configurations"""

    def __init__(self):
        self._models = {}
        self.logger = logging.getLogger(__name__)

    def register_model(self, provider: LLMProvider, model: BaseLanguageModel) -> None:
        """Register an LLM model for a specific provider"""
        self._models[provider] = model

    def get_model(self, provider: LLMProvider) -> BaseLanguageModel:
        """Get LLM model for a provider"""
        if provider not in self._models:
            raise ValueError(f"Model for provider {provider.value} not registered")
        return self._models[provider]

    def create_model(self, provider: LLMProvider, config: Dict[str, Any]) -> BaseLanguageModel:
        """Factory method to create LLM models"""
        try:
            if provider == LLMProvider.OPENAI:
                from langchain.llms.openai import OpenAI
                return OpenAI(**config)
            elif provider == LLMProvider.ANTHROPIC:
                from langchain.llms.anthropic import Anthropic
                return Anthropic(**config)
            elif provider == LLMProvider.HUGGINGFACE:
                from langchain.llms.huggingface_hub import HuggingFaceHub
                return HuggingFaceHub(**config)
            elif provider == LLMProvider.OLLAMA:
                from langchain.llms.ollama import Ollama
                return Ollama(**config)
            elif provider == LLMProvider.AZURE_OPENAI:
                from langchain.llms.azure_openai import AzureOpenAI
                return AzureOpenAI(**config)
            else:
                raise ValueError(f"Unsupported LLM provider: {provider.value}")
        except ImportError as e:
            raise ImportError(f"Required package for {provider.value} not installed: {e}")


class RetrieverManager:
    """Manages retriever instances and configurations"""

    def __init__(self):
        self._retrievers = {}
        self.logger = logging.getLogger(__name__)

    def register_retriever(self, name: str, retriever: BaseRetriever) -> None:
        """Register a retriever with a name"""
        self._retrievers[name] = retriever

    def get_retriever(self, name: str) -> BaseRetriever:
        """Get retriever by name"""
        if name not in self._retrievers:
            raise ValueError(f"Retriever '{name}' not found")
        return self._retrievers[name]

    def create_vector_retriever(self, config: Dict[str, Any]) -> BaseRetriever:
        """Create a vector store retriever"""
        # Implementation would depend on specific vector store
        # This is a placeholder for the interface
        raise NotImplementedError("Vector retriever creation not implemented")


class AbstractAgent(ABC):
    """Abstract base class for all agents"""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.llm_manager = LLMManager()
        self.retriever_manager = RetrieverManager()
        self.callback_manager = None
        self.memory = None
        self.chain = None
        self.logger = logging.getLogger(f"{__name__}.{config.name}")

        # Initialize components
        self._setup_logging()
        self._setup_callbacks()
        self._setup_memory()

    def _setup_logging(self):
        """Setup logging configuration"""
        if self.config.verbose:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)

    def _setup_callbacks(self):
        """Setup async callback manager"""
        if self.config.callbacks:
            self.callback_manager = AsyncCallbackManager(self.config.callbacks)

    def _setup_memory(self):
        """Setup conversation memory"""
        memory_config = self.config.memory_config or {}
        self.memory = ConversationBufferMemory(
            return_messages=True,
            **memory_config
        )

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the agent components"""
        pass

    @abstractmethod
    async def run(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> Any:
        """Run the agent with input data"""
        pass

    @abstractmethod
    async def arun(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> Any:
        """Async run the agent with input data"""
        pass

    async def cleanup(self) -> None:
        """Cleanup resources"""
        if self.callback_manager:
            # Cleanup callback manager if needed
            pass


class ConversationalAgent(AbstractAgent):
    """Agent for conversational interactions"""

    async def initialize(self) -> None:
        """Initialize conversational agent"""
        # Create LLM
        llm = self.llm_manager.create_model(
            self.config.llm_provider,
            self.config.llm_config
        )

        # Create conversation chain
        from langchain.chains.conversation.base import ConversationChain

        self.chain = ConversationChain(
            llm=llm,
            memory=self.memory,
            verbose=self.config.verbose
        )

        self.logger.info(f"Initialized conversational agent: {self.config.name}")

    async def run(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> str:
        """Run conversational agent synchronously"""
        if isinstance(input_data, dict):
            message = input_data.get("message", str(input_data))
        else:
            message = input_data

        return self.chain.run(message)

    async def arun(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> str:
        """Run conversational agent asynchronously"""
        if isinstance(input_data, dict):
            message = input_data.get("message", str(input_data))
        else:
            message = input_data

        config = RunnableConfig(callbacks=self.callback_manager) if self.callback_manager else None

        try:
            if self.callback_manager:
                await self.callback_manager.on_agent_start(self.config.name)

            result = await self.chain.arun(message, config=config)

            if self.callback_manager:
                await self.callback_manager.on_agent_finish(self.config.name, result)

            return result
        except Exception as e:
            if self.callback_manager:
                await self.callback_manager.on_agent_error(self.config.name, e)
            raise


class RetrievalQAAgent(AbstractAgent):
    """Agent for retrieval-based question answering"""

    async def initialize(self) -> None:
        """Initialize retrieval QA agent"""
        if not self.config.retriever_config:
            raise ValueError("Retriever config required for RetrievalQAAgent")

        # Create LLM
        llm = self.llm_manager.create_model(
            self.config.llm_provider,
            self.config.llm_config
        )

        # Create retriever (this would need to be implemented based on your vector store)
        retriever_name = self.config.retriever_config.get("name", "default")
        if retriever_name in self.retriever_manager._retrievers:
            retriever = self.retriever_manager.get_retriever(retriever_name)
        else:
            # Create new retriever based on config
            retriever = self.retriever_manager.create_vector_retriever(self.config.retriever_config)

        # Create retrieval QA chain
        from langchain.chains import RetrievalQA

        self.chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            verbose=self.config.verbose
        )

        self.logger.info(f"Initialized retrieval QA agent: {self.config.name}")

    async def run(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Run retrieval QA agent synchronously"""
        query = input_data if isinstance(input_data, str) else input_data.get("query", str(input_data))
        return self.chain({"query": query})

    async def arun(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Run retrieval QA agent asynchronously"""
        query = input_data if isinstance(input_data, str) else input_data.get("query", str(input_data))

        config = RunnableConfig(callbacks=self.callback_manager) if self.callback_manager else None

        try:
            if self.callback_manager:
                await self.callback_manager.on_agent_start(self.config.name)

            result = await self.chain.acall({"query": query}, config=config)

            if self.callback_manager:
                await self.callback_manager.on_agent_finish(self.config.name, result)

            return result
        except Exception as e:
            if self.callback_manager:
                await self.callback_manager.on_agent_error(self.config.name, e)
            raise


class ToolUsingAgent(AbstractAgent):
    """Agent that can use tools"""

    async def initialize(self) -> None:
        """Initialize tool-using agent"""
        if not self.config.tools:
            raise ValueError("Tools required for ToolUsingAgent")

        # Create LLM
        llm = self.llm_manager.create_model(
            self.config.llm_provider,
            self.config.llm_config
        )

        # Create agent with tools
        from langchain.agents import initialize_agent, AgentType as LCAgentType

        self.chain = initialize_agent(
            tools=self.config.tools,
            llm=llm,
            agent=LCAgentType.ZERO_SHOT_REACT_DESCRIPTION,
            memory=self.memory,
            verbose=self.config.verbose,
            max_iterations=self.config.max_iterations
        )

        self.logger.info(f"Initialized tool-using agent: {self.config.name}")

    async def run(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> str:
        """Run tool-using agent synchronously"""
        message = input_data if isinstance(input_data, str) else input_data.get("input", str(input_data))
        return self.chain.run(message)

    async def arun(self, input_data: Union[str, Dict[str, Any]], **kwargs) -> str:
        """Run tool-using agent asynchronously"""
        message = input_data if isinstance(input_data, str) else input_data.get("input", str(input_data))

        config = RunnableConfig(callbacks=self.callback_manager) if self.callback_manager else None

        try:
            if self.callback_manager:
                await self.callback_manager.on_agent_start(self.config.name)

            result = await self.chain.arun(message, config=config)

            if self.callback_manager:
                await self.callback_manager.on_agent_finish(self.config.name, result)

            return result
        except Exception as e:
            if self.callback_manager:
                await self.callback_manager.on_agent_error(self.config.name, e)
            raise


class AgentOrchestrator:
    """Orchestrates multiple agents and manages their lifecycle"""

    def __init__(self):
        self.agents: Dict[str, AbstractAgent] = {}
        self.logger = logging.getLogger(__name__)

    async def register_agent(self, agent: AbstractAgent) -> None:
        """Register and initialize an agent"""
        await agent.initialize()
        self.agents[agent.config.name] = agent
        self.logger.info(f"Registered agent: {agent.config.name}")

    def get_agent(self, name: str) -> AbstractAgent:
        """Get agent by name"""
        if name not in self.agents:
            raise ValueError(f"Agent '{name}' not found")
        return self.agents[name]

    async def run_agent(self, agent_name: str, input_data: Union[str, Dict[str, Any]], **kwargs) -> Any:
        """Run a specific agent"""
        agent = self.get_agent(agent_name)
        return await agent.arun(input_data, **kwargs)

    async def run_pipeline(self, pipeline: List[Dict[str, Any]]) -> List[Any]:
        """Run a pipeline of agents"""
        results = []
        current_input = None

        for step in pipeline:
            agent_name = step["agent"]
            input_data = step.get("input", current_input)
            transform = step.get("transform", lambda x: x)

            result = await self.run_agent(agent_name, input_data)
            transformed_result = transform(result)
            results.append(transformed_result)
            current_input = transformed_result

        return results

    async def cleanup_all(self) -> None:
        """Cleanup all registered agents"""
        for agent in self.agents.values():
            await agent.cleanup()
        self.logger.info("Cleaned up all agents")


class AgentFactory:
    """Factory for creating different types of agents"""

    @staticmethod
    def create_agent(config: AgentConfig) -> AbstractAgent:
        """Create an agent based on configuration"""
        if config.agent_type == AgentType.CONVERSATIONAL:
            return ConversationalAgent(config)
        elif config.agent_type == AgentType.RETRIEVAL_QA:
            return RetrievalQAAgent(config)
        elif config.agent_type == AgentType.TOOL_USING:
            return ToolUsingAgent(config)
        else:
            raise ValueError(f"Unsupported agent type: {config.agent_type}")


# Example usage and utilities
class StreamingCallback(BaseAgentCallback):
    """Callback for streaming agent responses"""

    def __init__(self, on_token: Optional[Callable[[str], None]] = None):
        self.on_token = on_token

    async def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Called when LLM generates a new token"""
        if self.on_token:
            self.on_token(token)


class MetricsCallback(BaseAgentCallback):
    """Callback for collecting agent metrics"""

    def __init__(self):
        self.metrics = {
            "agent_runs": 0,
            "successful_runs": 0,
            "failed_runs": 0,
            "total_tokens": 0,
            "tool_uses": {}
        }

    async def on_agent_start(self, agent_name: str, **kwargs) -> None:
        self.metrics["agent_runs"] += 1
        self.logger.info(f"Agent {agent_name} started")

    async def on_agent_finish(self, agent_name: str, result: Any, **kwargs) -> None:
        self.metrics["successful_runs"] += 1
        self.logger.info(f"Agent {agent_name} finished successfully")

    async def on_agent_error(self, agent_name: str, error: Exception, **kwargs) -> None:
        self.metrics["failed_runs"] += 1
        self.logger.error(f"Agent {agent_name} failed: {error}")

    async def on_tool_start(self, tool_name: str, inputs: Dict[str, Any], **kwargs) -> None:
        if tool_name not in self.metrics["tool_uses"]:
            self.metrics["tool_uses"][tool_name] = 0
        self.metrics["tool_uses"][tool_name] += 1

    async def on_llm_end(self, response, **kwargs) -> None:
        """Track token usage"""
        if hasattr(response, 'llm_output') and response.llm_output:
            token_usage = response.llm_output.get('token_usage', {})
            self.metrics["total_tokens"] += token_usage.get('total_tokens', 0)

    def get_metrics(self) -> Dict[str, Any]:
        """Get collected metrics"""
        return self.metrics.copy()


class LoggingCallback(BaseAgentCallback):
    """Enhanced logging callback"""

    def __init__(self, log_file: Optional[str] = None):
        self.logger = logging.getLogger(f"{__name__}.LoggingCallback")
        if log_file:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    async def on_agent_start(self, agent_name: str, **kwargs) -> None:
        self.logger.info(f"🚀 Agent '{agent_name}' started")

    async def on_agent_finish(self, agent_name: str, result: Any, **kwargs) -> None:
        self.logger.info(f"✅ Agent '{agent_name}' completed successfully")

    async def on_agent_error(self, agent_name: str, error: Exception, **kwargs) -> None:
        self.logger.error(f"❌ Agent '{agent_name}' failed: {error}")

    async def on_tool_start(self, tool_name: str, inputs: Dict[str, Any], **kwargs) -> None:
        self.logger.info(f"🔧 Tool '{tool_name}' started with inputs: {inputs}")

    async def on_tool_end(self, tool_name: str, output: Any, **kwargs) -> None:
        self.logger.info(f"🔧 Tool '{tool_name}' completed")


class DocumentProcessor:
    """Advanced utility class for processing documents for retrieval"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    @staticmethod
    async def process_pdf(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
        """Process PDF and return text chunks with metadata"""
        try:
            from langchain.document_loaders import PyPDFLoader
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            loader = PyPDFLoader(file_path)

            # Load documents
            if hasattr(loader, 'aload'):
                documents = await loader.aload()
            else:
                # Fallback to sync loading
                documents = loader.load()

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )

            chunks = text_splitter.split_documents(documents)

            # Extract text with metadata
            processed_chunks = []
            for i, chunk in enumerate(chunks):
                text = chunk.page_content
                metadata = chunk.metadata

                # Add chunk index to metadata
                metadata['chunk_index'] = i
                metadata['source_file'] = file_path
                metadata['chunk_size'] = len(text)

                processed_chunks.append({
                    'text': text,
                    'metadata': metadata
                })

            return processed_chunks

        except ImportError:
            raise ImportError("PyPDF2 or pypdf package required for PDF processing. Install with: pip install pypdf")
        except Exception as e:
            raise Exception(f"Error processing PDF {file_path}: {str(e)}")

    @staticmethod
    async def process_text_file(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[
        Dict[str, Any]]:
        """Process text file and return chunks with metadata"""
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            import os

            # Read file
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()

            # Get file metadata
            file_stat = os.stat(file_path)
            base_metadata = {
                'source_file': file_path,
                'file_size': file_stat.st_size,
                'modified_time': file_stat.st_mtime,
                'file_type': 'text'
            }

            # Split text
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
            )

            chunks = text_splitter.split_text(text)

            # Create chunks with metadata
            processed_chunks = []
            for i, chunk_text in enumerate(chunks):
                chunk_metadata = base_metadata.copy()
                chunk_metadata.update({
                    'chunk_index': i,
                    'chunk_size': len(chunk_text),
                    'start_char': i * (chunk_size - chunk_overlap),
                    'end_char': i * (chunk_size - chunk_overlap) + len(chunk_text)
                })

                processed_chunks.append({
                    'text': chunk_text,
                    'metadata': chunk_metadata
                })

            return processed_chunks

        except Exception as e:
            raise Exception(f"Error processing text file {file_path}: {str(e)}")

    @staticmethod
    async def process_markdown(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[
        Dict[str, Any]]:
        """Process Markdown file with header-aware chunking"""
        try:
            from langchain.text_splitter import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
            import os

            # Read markdown file
            with open(file_path, 'r', encoding='utf-8') as file:
                markdown_text = file.read()

            # Split by headers first
            headers_to_split_on = [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
                ("####", "Header 4"),
            ]

            markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
            md_header_splits = markdown_splitter.split_text(markdown_text)

            # Further split large sections
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            # Get file metadata
            file_stat = os.stat(file_path)

            processed_chunks = []
            chunk_index = 0

            for doc in md_header_splits:
                # Split large documents further
                if len(doc.page_content) > chunk_size:
                    sub_chunks = text_splitter.split_text(doc.page_content)
                    for sub_chunk in sub_chunks:
                        metadata = doc.metadata.copy()
                        metadata.update({
                            'source_file': file_path,
                            'file_size': file_stat.st_size,
                            'file_type': 'markdown',
                            'chunk_index': chunk_index,
                            'chunk_size': len(sub_chunk)
                        })

                        processed_chunks.append({
                            'text': sub_chunk,
                            'metadata': metadata
                        })
                        chunk_index += 1
                else:
                    metadata = doc.metadata.copy()
                    metadata.update({
                        'source_file': file_path,
                        'file_size': file_stat.st_size,
                        'file_type': 'markdown',
                        'chunk_index': chunk_index,
                        'chunk_size': len(doc.page_content)
                    })

                    processed_chunks.append({
                        'text': doc.page_content,
                        'metadata': metadata
                    })
                    chunk_index += 1

            return processed_chunks

        except ImportError:
            raise ImportError("Markdown processing requires langchain text splitters")
        except Exception as e:
            raise Exception(f"Error processing Markdown file {file_path}: {str(e)}")

    @staticmethod
    async def process_directory(
            directory_path: str,
            file_extensions: List[str] = None,
            chunk_size: int = 1000,
            chunk_overlap: int = 200,
            max_files: int = None
    ) -> List[Dict[str, Any]]:
        """Process all supported files in a directory"""
        import os
        from pathlib import Path

        if file_extensions is None:
            file_extensions = ['.txt', '.md', '.pdf', '.py', '.js', '.html', '.css']

        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Directory {directory_path} does not exist or is not a directory")

        all_chunks = []
        files_processed = 0

        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in file_extensions:
                if max_files and files_processed >= max_files:
                    break

                try:
                    if file_path.suffix.lower() == '.pdf':
                        chunks = await DocumentProcessor.process_pdf(str(file_path), chunk_size, chunk_overlap)
                    elif file_path.suffix.lower() == '.md':
                        chunks = await DocumentProcessor.process_markdown(str(file_path), chunk_size, chunk_overlap)
                    else:
                        chunks = await DocumentProcessor.process_text_file(str(file_path), chunk_size, chunk_overlap)

                    all_chunks.extend(chunks)
                    files_processed += 1

                except Exception as e:
                    logging.warning(f"Failed to process {file_path}: {str(e)}")
                    continue

        return all_chunks

    @staticmethod
    async def create_vector_store(
            texts: Union[List[str], List[Dict[str, Any]]],
            store_type: str = "chroma",
            persist_directory: str = "./vector_db",
            collection_name: str = "documents",
            embedding_model: str = "openai"
    ) -> BaseRetriever:
        """Create vector store from texts with enhanced options"""
        try:
            # Import embeddings
            if embedding_model == "openai":
                from langchain.embeddings import OpenAIEmbeddings
                embeddings = OpenAIEmbeddings()
            elif embedding_model == "huggingface":
                from langchain.embeddings import HuggingFaceEmbeddings
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            else:
                raise ValueError(f"Unsupported embedding model: {embedding_model}")

            # Process input texts
            if isinstance(texts[0], dict):
                # Extract texts and metadata
                text_content = [item['text'] for item in texts]
                metadatas = [item.get('metadata', {}) for item in texts]
            else:
                # Simple text list
                text_content = texts
                metadatas = [{"chunk_index": i} for i in range(len(texts))]

            # Create vector store
            if store_type == "chroma":
                from langchain.vectorstores import Chroma

                vectorstore = Chroma.from_texts(
                    texts=text_content,
                    embedding=embeddings,
                    metadatas=metadatas,
                    persist_directory=persist_directory,
                    collection_name=collection_name
                )
                vectorstore.persist()

            elif store_type == "faiss":
                from langchain.vectorstores import FAISS

                vectorstore = FAISS.from_texts(
                    texts=text_content,
                    embedding=embeddings,
                    metadatas=metadatas
                )
                vectorstore.save_local(persist_directory)

            elif store_type == "pinecone":
                from langchain.vectorstores import Pinecone
                import pinecone

                # Initialize Pinecone (requires API key and environment)
                api_key = os.getenv("PINECONE_API_KEY")
                environment = os.getenv("PINECONE_ENVIRONMENT")

                if not api_key or not environment:
                    raise ValueError("PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set")

                pinecone.init(api_key=api_key, environment=environment)

                vectorstore = Pinecone.from_texts(
                    texts=text_content,
                    embedding=embeddings,
                    metadatas=metadatas,
                    index_name=collection_name
                )

            else:
                raise ValueError(f"Unsupported vector store type: {store_type}")

            return vectorstore.as_retriever()

        except ImportError as e:
            raise ImportError(f"Required package for {store_type} not installed: {e}")
        except Exception as e:
            raise Exception(f"Error creating vector store: {str(e)}")

    @staticmethod
    async def load_vector_store(
            store_type: str = "chroma",
            persist_directory: str = "./vector_db",
            collection_name: str = "documents",
            embedding_model: str = "openai"
    ) -> BaseRetriever:
        """Load existing vector store"""
        try:
            # Import embeddings
            if embedding_model == "openai":
                from langchain.embeddings import OpenAIEmbeddings
                embeddings = OpenAIEmbeddings()
            elif embedding_model == "huggingface":
                from langchain.embeddings import HuggingFaceEmbeddings
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            else:
                raise ValueError(f"Unsupported embedding model: {embedding_model}")

            # Load vector store
            if store_type == "chroma":
                from langchain.vectorstores import Chroma

                vectorstore = Chroma(
                    persist_directory=persist_directory,
                    embedding_function=embeddings,
                    collection_name=collection_name
                )

            elif store_type == "faiss":
                from langchain.vectorstores import FAISS
                vectorstore = FAISS.load_local(persist_directory, embeddings)

            elif store_type == "pinecone":
                from langchain.vectorstores import Pinecone
                import pinecone

                api_key = os.getenv("PINECONE_API_KEY")
                environment = os.getenv("PINECONE_ENVIRONMENT")

                if not api_key or not environment:
                    raise ValueError("PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set")

                pinecone.init(api_key=api_key, environment=environment)
                vectorstore = Pinecone.from_existing_index(collection_name, embeddings)

            else:
                raise ValueError(f"Unsupported vector store type: {store_type}")

            return vectorstore.as_retriever()

        except Exception as e:
            raise Exception(f"Error loading vector store: {str(e)}")


class WebSearchTool(BaseTool):
    """Example web search tool"""
    name = "web_search"
    description = "Search the web for current information"

    def _run(self, query: str) -> str:
        """Synchronous search"""
        # Placeholder implementation
        return f"Search results for: {query}"

    async def _arun(self, query: str) -> str:
        """Asynchronous search"""
        # Placeholder implementation
        await asyncio.sleep(0.1)  # Simulate API call
        return f"Search results for: {query}"


class CalculatorTool(BaseTool):
    """Example calculator tool"""
    name = "calculator"
    description = "Perform mathematical calculations"

    def _run(self, expression: str) -> str:
        """Synchronous calculation"""
        try:
            import math
            # Safe evaluation of mathematical expressions
            allowed_names = {
                k: v for k, v in math.__dict__.items() if not k.startswith("__")
            }
            allowed_names.update({"abs": abs, "round": round})

            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"

    async def _arun(self, expression: str) -> str:
        """Asynchronous calculation"""
        return self._run(expression)

class ConfigBuilder:
    """Builder class for creating agent configurations"""

    def __init__(self, name: str, agent_type: AgentType):
        self.config = AgentConfig(name=name, agent_type=agent_type, llm_provider=LLMProvider.OPENAI)

    def with_llm(self, provider: LLMProvider, **kwargs) -> 'ConfigBuilder':
        """Configure LLM settings"""
        self.config.llm_provider = provider
        self.config.llm_config = kwargs
        return self

    def with_memory(self, **kwargs) -> 'ConfigBuilder':
        """Configure memory settings"""
        self.config.memory_config = kwargs
        return self

    def with_retriever(self, **kwargs) -> 'ConfigBuilder':
        """Configure retriever settings"""
        self.config.retriever_config = kwargs
        return self

    def with_tools(self, tools: List[BaseTool]) -> 'ConfigBuilder':
        """Add tools to the configuration"""
        self.config.tools = tools
        return self

    def with_callbacks(self, callbacks: List[AsyncCallbackHandler]) -> 'ConfigBuilder':
        """Add callbacks to the configuration"""
        self.config.callbacks = callbacks
        return self

    def with_system_message(self, message: str) -> 'ConfigBuilder':
        """Set system message"""
        self.config.system_message = message
        return self

    def verbose(self, enabled: bool = True) -> 'ConfigBuilder':
        """Enable verbose mode"""
        self.config.verbose = enabled
        return self

    def max_iterations(self, iterations: int) -> 'ConfigBuilder':
        """Set maximum iterations"""
        self.config.max_iterations = iterations
        return self

    def build(self) -> AgentConfig:
        """Build the configuration"""
        return self.config

@asynccontextmanager
async def agent_session(orchestrator: AgentOrchestrator):
    """Context manager for agent sessions"""
    try:
        yield orchestrator
    finally:
        await orchestrator.cleanup_all()


# Example configuration templates
EXAMPLE_CONFIGS = {
    "openai_chat": AgentConfig(
        name="openai_chatbot",
        agent_type=AgentType.CONVERSATIONAL,
        llm_provider=LLMProvider.OPENAI,
        llm_config={"model_name": "gpt-3.5-turbo", "temperature": 0.7},
        system_message="You are a helpful assistant."
    ),

    "retrieval_qa": AgentConfig(
        name="qa_agent",
        agent_type=AgentType.RETRIEVAL_QA,
        llm_provider=LLMProvider.OPENAI,
        llm_config={"model_name": "gpt-3.5-turbo", "temperature": 0.3},
        retriever_config={"name": "document_retriever", "k": 5}
    ),

    "tool_agent": AgentConfig(
        name="tool_assistant",
        agent_type=AgentType.TOOL_USING,
        llm_provider=LLMProvider.OPENAI,
        llm_config={"model_name": "gpt-4", "temperature": 0.1},
        tools=[],  # Add your tools here
        max_iterations=5
    )
}

async def run():
# Create agent configuration
    config = AgentConfig(
        name="my_chatbot",
        agent_type=AgentType.CONVERSATIONAL,
        llm_provider=LLMProvider.OPENAI,
        llm_config={"model_name": "gpt-4", "temperature": 0.7}
    )

    # Create and register agent
    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Run agent
    response = await orchestrator.run_agent("my_chatbot", "Hello, how are you?")


# Usage Examples and Demo
async def demo_conversational_agent():
    """Demo: Simple conversational agent"""
    print("=== Conversational Agent Demo ===")

    # Create configuration
    config = (ConfigBuilder("chatbot", AgentType.CONVERSATIONAL)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.7)
              .with_system_message("You are a helpful assistant.")
              .verbose(True)
              .build())

    # Add callbacks
    metrics_callback = MetricsCallback()
    logging_callback = LoggingCallback()
    config.callbacks = [metrics_callback, logging_callback]

    # Create and initialize agent
    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Run conversations
    responses = []
    questions = [
        "Hello, what can you help me with?",
        "Tell me a joke about programming",
        "What's the weather like today?"
    ]

    for question in questions:
        print(f"User: {question}")
        response = await orchestrator.run_agent("chatbot", question)
        print(f"Assistant: {response}\n")
        responses.append(response)

    # Get metrics
    print("Metrics:", metrics_callback.get_metrics())
    await orchestrator.cleanup_all()
    return responses


async def demo_tool_using_agent():
    """Demo: Agent with custom tools"""
    print("=== Tool-Using Agent Demo ===")

    # Create tools
    calculator = CalculatorTool()
    web_search = WebSearchTool()

    # Create configuration
    config = (ConfigBuilder("tool_agent", AgentType.TOOL_USING)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.1)
              .with_tools([calculator, web_search])
              .max_iterations(5)
              .verbose(True)
              .build())

    # Create and initialize agent
    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Run tasks
    tasks = [
        "Calculate the square root of 144",
        "What's 25 * 4 + 10?",
        "Search for information about Python programming"
    ]

    for task in tasks:
        print(f"Task: {task}")
        response = await orchestrator.run_agent("tool_agent", task)
        print(f"Response: {response}\n")

    await orchestrator.cleanup_all()


async def demo_retrieval_qa_agent():
    """Demo: Retrieval QA agent with document processing"""
    print("=== Retrieval QA Agent Demo ===")

    # Create sample documents
    sample_docs = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
        "LangChain is a framework for developing applications powered by language models.",
        "Vector databases store high-dimensional vectors for similarity search operations."
    ]

    # Create vector store
    retriever = await DocumentProcessor.create_vector_store(sample_docs, "chroma", "./demo_db")

    # Register retriever
    orchestrator = AgentOrchestrator()
    agent_manager = orchestrator.agents

    # Create configuration
    config = (ConfigBuilder("qa_agent", AgentType.RETRIEVAL_QA)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.3)
              .with_retriever(name="demo_retriever", k=2)
              .build())

    # Create agent and register retriever
    agent = AgentFactory.create_agent(config)
    agent.retriever_manager.register_retriever("demo_retriever", retriever)
    await orchestrator.register_agent(agent)

    # Ask questions
    questions = [
        "What is Python programming language?",
        "Tell me about machine learning",
        "What is LangChain used for?"
    ]

    for question in questions:
        print(f"Question: {question}")
        response = await orchestrator.run_agent("qa_agent", question)
        print(f"Answer: {response['result']}")
        print(f"Sources: {len(response.get('source_documents', []))} documents\n")

    await orchestrator.cleanup_all()


async def demo_multi_agent_pipeline():
    """Demo: Multi-agent pipeline execution"""
    print("=== Multi-Agent Pipeline Demo ===")

    # Create multiple agents
    orchestrator = AgentOrchestrator()

    # Planning agent
    planner_config = (ConfigBuilder("planner", AgentType.PLANNING)
                      .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.3)
                      .build())
    planner = AgentFactory.create_agent(planner_config)
    await orchestrator.register_agent(planner)

    # Conversational agent for execution
    executor_config = (ConfigBuilder("executor", AgentType.CONVERSATIONAL)
                       .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.5)
                       .build())
    executor = AgentFactory.create_agent(executor_config)
    await orchestrator.register_agent(executor)

    # Define pipeline
    pipeline = [
        {
            "agent": "planner",
            "input": "Plan a simple Python web application using Flask",
            "transform": lambda x: f"Execute this plan: {x}"
        },
        {
            "agent": "executor",
            "transform": lambda x: x
        }
    ]

    # Run pipeline
    results = await orchestrator.run_pipeline(pipeline)

    print("Planning Result:")
    print(results[0])
    print("\nExecution Result:")
    print(results[1])

    await orchestrator.cleanup_all()


async def demo_reactive_agent():
    """Demo: Reactive agent with event handling"""
    print("=== Reactive Agent Demo ===")

    # Create reactive agent
    config = (ConfigBuilder("reactive_agent", AgentType.REACTIVE)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.7)
              .build())

    orchestrator = AgentOrchestrator()
    reactive_agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(reactive_agent)

    # Add custom event handlers
    async def handle_alert(data):
        print(f"🚨 Alert Handler: {data}")

    async def handle_notification(data):
        print(f"📧 Notification Handler: {data}")

    reactive_agent.add_trigger("alert", handle_alert)
    reactive_agent.add_trigger("notification", handle_notification)

    # Start event loop in background
    event_loop_task = asyncio.create_task(reactive_agent.start_event_loop())

    # Emit some events
    await reactive_agent.emit_event("alert", "System overload detected")
    await reactive_agent.emit_event("notification", "New message received")
    await reactive_agent.emit_event("unknown", "This will be processed by LLM")

    # Wait a bit for processing
    await asyncio.sleep(2)

    # Stop the event loop
    reactive_agent.stop_event_loop()
    await event_loop_task

    await orchestrator.cleanup_all()


# Main demo function
async def run_all_demos():
    """Run all demonstration examples"""
    print("🚀 Starting LangChain Agent Layer Demos\n")

    try:
        await demo_conversational_agent()
        await demo_tool_using_agent()
        # await demo_retrieval_qa_agent()  # Uncomment if you have OpenAI API key
        await demo_multi_agent_pipeline()
        await demo_reactive_agent()

    except Exception as e:
        print(f"Demo failed: {e}")
        print("Note: Some demos require OpenAI API key to be set in environment")
