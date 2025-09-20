
import asyncio
import os
import json
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

# LangChain imports
from langchain.tools import BaseTool, Tool
from langchain.tools.file_management import WriteFileTool, ReadFileTool
from langchain.agents import load_tools
from langchain.schema import BaseRetriever
from langchain.callbacks.base import AsyncCallbackHandler

# Import our agent framework (assuming it's in the same directory)
from langchain_agent_layer import (
    AgentConfig, AgentType, LLMProvider, AgentOrchestrator,
    AgentFactory, ConfigBuilder, MetricsCallback, LoggingCallback,
    DocumentProcessor, WebSearchTool, CalculatorTool, BaseAgentCallback
)



class APITool(BaseTool):
    """Tool for making API calls"""
    name = "api_call"
    description = "Make HTTP API calls to external services"

    def __init__(self, base_url: str = "", headers: Dict[str, str] = None):
        super().__init__()
        self.base_url = base_url
        self.headers = headers or {}

    def _run(self, endpoint: str, method: str = "GET", data: str = None) -> str:
        """Make API call synchronously"""
        try:
            url = f"{self.base_url}/{endpoint.lstrip('/')}"

            if method.upper() == "GET":
                response = requests.get(url, headers=self.headers)
            elif method.upper() == "POST":
                json_data = json.loads(data) if data else None
                response = requests.post(url, json=json_data, headers=self.headers)
            else:
                return f"Unsupported HTTP method: {method}"

            response.raise_for_status()
            return response.text

        except requests.RequestException as e:
            return f"API Error: {str(e)}"
        except json.JSONDecodeError as e:
            return f"JSON Error: {str(e)}"

    async def _arun(self, endpoint: str, method: str = "GET", data: str = None) -> str:
        """Make API call asynchronously"""
        # For simplicity, using sync version. In production, use aiohttp
        return self._run(endpoint, method, data)


class FileSystemTool(BaseTool):
    """Enhanced file system operations tool"""
    name = "file_operations"
    description = "Perform file system operations like list, create, delete files and directories"

    def _run(self, operation: str, path: str = "", content: str = "") -> str:
        """Execute file system operations"""
        try:
            path_obj = Path(path) if path else Path.cwd()

            if operation == "list":
                if path_obj.is_dir():
                    items = list(path_obj.iterdir())
                    return "\n".join([f"{'📁' if item.is_dir() else '📄'} {item.name}" for item in items])
                else:
                    return f"Path {path} is not a directory"

            elif operation == "read":
                if path_obj.exists() and path_obj.is_file():
                    return path_obj.read_text(encoding='utf-8')
                else:
                    return f"File {path} does not exist"

            elif operation == "write":
                path_obj.write_text(content, encoding='utf-8')
                return f"Successfully wrote to {path}"

            elif operation == "create_dir":
                path_obj.mkdir(parents=True, exist_ok=True)
                return f"Directory {path} created"

            elif operation == "delete":
                if path_obj.exists():
                    if path_obj.is_file():
                        path_obj.unlink()
                        return f"File {path} deleted"
                    elif path_obj.is_dir():
                        path_obj.rmdir()
                        return f"Directory {path} deleted"
                else:
                    return f"Path {path} does not exist"

            else:
                return f"Unknown operation: {operation}"

        except Exception as e:
            return f"File operation error: {str(e)}"

    async def _arun(self, operation: str, path: str = "", content: str = "") -> str:
        """Execute file system operations asynchronously"""
        return self._run(operation, path, content)


class DatabaseTool(BaseTool):
    """Tool for database operations (SQLite example)"""
    name = "database"
    description = "Execute SQL queries on SQLite database"

    def __init__(self, db_path: str = "agent_data.db"):
        super().__init__()
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize database with sample tables"""
        import sqlite3

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create sample tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY,
                message TEXT NOT NULL,
                level TEXT DEFAULT 'info',
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def _run(self, query: str) -> str:
        """Execute SQL query"""
        import sqlite3

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute(query)

            if query.strip().upper().startswith('SELECT'):
                results = cursor.fetchall()
                columns = [description[0] for description in cursor.description]

                if results:
                    # Format as table
                    output = " | ".join(columns) + "\n"
                    output += "-" * len(output) + "\n"
                    for row in results:
                        output += " | ".join(str(cell) for cell in row) + "\n"
                    return output
                else:
                    return "No results found"
            else:
                conn.commit()
                return f"Query executed successfully. Rows affected: {cursor.rowcount}"

        except sqlite3.Error as e:
            return f"Database error: {str(e)}"
        finally:
            if conn:
                conn.close()

    async def _arun(self, query: str) -> str:
        """Execute SQL query asynchronously"""
        return self._run(query)


class EmailTool(BaseTool):
    """Tool for sending emails (mock implementation)"""
    name = "send_email"
    description = "Send emails to specified recipients"

    def _run(self, to: str, subject: str, body: str) -> str:
        """Send email (mock implementation)"""
        # In production, integrate with actual email service
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        mock_email = f"""
        📧 EMAIL SENT 📧
        To: {to}
        Subject: {subject}
        Body: {body}
        Sent at: {timestamp}
        Status: ✅ Delivered (mock)
        """

        return mock_email.strip()

    async def _arun(self, to: str, subject: str, body: str) -> str:
        """Send email asynchronously"""
        await asyncio.sleep(0.1)  # Simulate network delay
        return self._run(to, subject, body)


# =====================================================================
# SPECIALIZED CALLBACKS
# =====================================================================

class ProgressCallback(BaseAgentCallback):
    """Callback to track and display progress"""

    def __init__(self):
        self.steps = []
        self.current_step = 0

    async def on_agent_start(self, agent_name: str, **kwargs) -> None:
        print(f"🚀 Starting {agent_name}...")
        self.current_step = 0

    async def on_tool_start(self, tool_name: str, inputs: Dict[str, Any], **kwargs) -> None:
        self.current_step += 1
        print(f"⚙️  Step {self.current_step}: Using {tool_name}")
        self.steps.append(f"Used {tool_name}")

    async def on_agent_finish(self, agent_name: str, result: Any, **kwargs) -> None:
        print(f"✅ {agent_name} completed {len(self.steps)} steps")


class CostTrackingCallback(BaseAgentCallback):
    """Callback to track API costs"""

    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0.0
        # Sample pricing (adjust based on actual API pricing)
        self.token_costs = {
            "gpt-4": 0.03 / 1000,  # $0.03 per 1K tokens
            "gpt-3.5-turbo": 0.002 / 1000,  # $0.002 per 1K tokens
        }

    async def on_llm_end(self, response, **kwargs) -> None:
        """Track token usage and costs"""
        if hasattr(response, 'llm_output') and response.llm_output:
            token_usage = response.llm_output.get('token_usage', {})
            tokens = token_usage.get('total_tokens', 0)
            model = response.llm_output.get('model_name', 'gpt-3.5-turbo')

            self.total_tokens += tokens
            cost = tokens * self.token_costs.get(model, 0.002 / 1000)
            self.total_cost += cost

            print(f"💰 Tokens used: {tokens}, Cost: ${cost:.4f}")

    def get_total_cost(self) -> Dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost
        }


# =====================================================================
# REAL-WORLD USE CASES
# =====================================================================

async def customer_support_agent_example():
    """Example: Customer support agent with multiple tools"""
    print("=== Customer Support Agent Example ===\n")

    # Create tools for customer support
    tools = [
        DatabaseTool(),  # For looking up customer data
        EmailTool(),  # For sending responses
        FileSystemTool(),  # For accessing knowledge base
        CalculatorTool()  # For pricing calculations
    ]

    # Create callbacks
    progress_callback = ProgressCallback()
    cost_callback = CostTrackingCallback()
    metrics_callback = MetricsCallback()

    # Build configuration
    config = (ConfigBuilder("support_agent", AgentType.TOOL_USING)
              .with_llm(LLMProvider.OPENAI,
                        model_name="gpt-4",
                        temperature=0.3)
              .with_tools(tools)
              .with_callbacks([progress_callback, cost_callback, metrics_callback])
              .with_system_message(
        "You are a helpful customer support agent. Use the available tools to "
        "help customers with their queries. Always be polite and thorough."
    )
              .max_iterations(10)
              .verbose(True)
              .build())

    # Initialize orchestrator
    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Sample customer queries
    customer_queries = [
        "I need to check my order status for order #12345",
        "Can you help me calculate a refund for a $150 item with 20% discount?",
        "I want to file a complaint about late delivery. Please send me an email confirmation."
    ]

    for i, query in enumerate(customer_queries, 1):
        print(f"Customer Query {i}: {query}")
        try:
            response = await orchestrator.run_agent("support_agent", query)
            print(f"Support Response: {response}\n")
        except Exception as e:
            print(f"Error handling query: {e}\n")

    # Display final metrics
    print("=== Session Summary ===")
    print(f"Metrics: {metrics_callback.get_metrics()}")
    print(f"Costs: {cost_callback.get_total_cost()}")

    await orchestrator.cleanup_all()


async def data_analyst_agent_example():
    """Example: Data analysis agent with API integration"""
    print("=== Data Analyst Agent Example ===\n")

    # Create specialized tools
    api_tool = APITool(base_url="https://jsonplaceholder.typicode.com")
    db_tool = DatabaseTool()
    file_tool = FileSystemTool()
    calc_tool = CalculatorTool()

    tools = [api_tool, db_tool, file_tool, calc_tool]

    # Setup agent
    config = (ConfigBuilder("data_analyst", AgentType.TOOL_USING)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.1)
              .with_tools(tools)
              .with_system_message(
        "You are a data analyst. Use available tools to fetch, analyze, and "
        "report on data. Always provide clear insights and save your findings."
    )
              .verbose(True)
              .build())

    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Analysis tasks
    analysis_tasks = [
        "Fetch user data from the API endpoint '/users' and analyze the distribution of users by city",
        "Create a summary report of the analysis and save it to a file called 'user_analysis.txt'",
        "Store the top 3 cities by user count in the database"
    ]

    for task in analysis_tasks:
        print(f"Task: {task}")
        response = await orchestrator.run_agent("data_analyst", task)
        print(f"Result: {response}\n")

    await orchestrator.cleanup_all()


async def content_creation_pipeline_example():
    """Example: Multi-agent content creation pipeline"""
    print("=== Content Creation Pipeline Example ===\n")

    orchestrator = AgentOrchestrator()

    # 1. Research Agent
    research_config = (ConfigBuilder("researcher", AgentType.TOOL_USING)
                       .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.3)
                       .with_tools([WebSearchTool(), FileSystemTool()])
                       .with_system_message(
        "You are a research specialist. Gather comprehensive information on topics.")
                       .build())

    # 2. Content Writer Agent
    writer_config = (ConfigBuilder("writer", AgentType.CONVERSATIONAL)
                     .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.7)
                     .with_system_message("You are a skilled content writer. Create engaging, well-structured content.")
                     .build())

    # 3. Editor Agent
    editor_config = (ConfigBuilder("editor", AgentType.CONVERSATIONAL)
                     .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.3)
                     .with_system_message(
        "You are an editor. Review and improve content for clarity, grammar, and flow.")
                     .build())

    # Register all agents
    for agent_config in [research_config, writer_config, editor_config]:
        agent = AgentFactory.create_agent(agent_config)
        await orchestrator.register_agent(agent)

    # Define content creation pipeline
    topic = "The Future of Artificial Intelligence in Healthcare"

    pipeline = [
        {
            "agent": "researcher",
            "input": f"Research the topic: {topic}. Find key trends, statistics, and expert opinions.",
            "transform": lambda x: f"Based on this research: {x}\n\nWrite a comprehensive article about {topic}."
        },
        {
            "agent": "writer",
            "transform": lambda x: f"Please edit and improve this article:\n\n{x}"
        },
        {
            "agent": "editor"
        }
    ]

    print(f"Creating content pipeline for topic: {topic}")
    results = await orchestrator.run_pipeline(pipeline)

    print("\n=== FINAL ARTICLE ===")
    print(results[-1])

    # Save the final article
    with open("ai_healthcare_article.txt", "w") as f:
        f.write(f"# {topic}\n\n{results[-1]}")
    print(f"\nArticle saved to 'ai_healthcare_article.txt'")

    await orchestrator.cleanup_all()


async def personal_assistant_example():
    """Example: Personal assistant with various capabilities"""
    print("=== Personal Assistant Example ===\n")

    # Create comprehensive tool set
    tools = [
        EmailTool(),
        FileSystemTool(),
        DatabaseTool(),
        CalculatorTool(),
        APITool()
    ]

    # Create assistant with callbacks
    progress_cb = ProgressCallback()
    cost_cb = CostTrackingCallback()

    config = (ConfigBuilder("personal_assistant", AgentType.TOOL_USING)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.5)
              .with_tools(tools)
              .with_callbacks([progress_cb, cost_cb])
              .with_system_message(
        "You are a personal assistant. Help with daily tasks including "
        "email management, file organization, calculations, and data lookup. "
        "Be proactive and suggest improvements when possible."
    )
              .max_iterations(15)
              .verbose(True)
              .build())

    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(agent)

    # Daily tasks
    daily_tasks = [
        "Create a daily task list and save it to 'todo.txt'. Include items like checking emails, project updates, and meeting preparation.",
        "Calculate my monthly expenses: rent $1200, groceries $400, utilities $150, transportation $200, entertainment $100",
        "Send a reminder email to john@example.com about our meeting tomorrow at 2 PM",
        "Create a folder structure for organizing my project files: Projects/2024/AI-Research with subfolders for data, code, and reports"
    ]

    print("🤖 Personal Assistant starting daily routine...\n")

    for i, task in enumerate(daily_tasks, 1):
        print(f"Task {i}: {task}")
        response = await orchestrator.run_agent("personal_assistant", task)
        print(f"✅ Completed: {response}\n")
        print("-" * 50 + "\n")

    print("📊 Daily Summary:")
    print(f"Total cost: ${cost_cb.get_total_cost()['total_cost']:.4f}")
    print(f"Tasks completed: {len(daily_tasks)}")

    await orchestrator.cleanup_all()


async def learning_assistant_example():
    """Example: Educational assistant with document processing"""
    print("=== Learning Assistant Example ===\n")

    # Create sample educational content
    study_materials = [
        "Machine Learning is a subset of AI that enables computers to learn without explicit programming.",
        "Supervised learning uses labeled datasets to train algorithms to classify or predict outcomes.",
        "Unsupervised learning finds hidden patterns in data without labeled examples.",
        "Neural networks are computing systems inspired by biological neural networks.",
        "Deep learning uses neural networks with multiple layers to model complex patterns.",
        "Natural Language Processing (NLP) helps computers understand human language.",
        "Computer Vision enables machines to interpret visual information from images and videos.",
        "Reinforcement Learning involves agents learning through interaction with an environment."
    ]

    # Create vector store for RAG
    retriever = await DocumentProcessor.create_vector_store(study_materials, "chroma", "./learning_db")

    # Setup learning assistant
    config = (ConfigBuilder("learning_assistant", AgentType.RETRIEVAL_QA)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-4", temperature=0.3)
              .with_retriever(name="study_materials", k=3)
              .with_system_message(
        "You are an educational assistant. Provide clear, comprehensive explanations "
        "and help students understand complex topics. Use examples when helpful."
    )
              .build())

    orchestrator = AgentOrchestrator()
    agent = AgentFactory.create_agent(config)
    agent.retriever_manager.register_retriever("study_materials", retriever)
    await orchestrator.register_agent(agent)

    # Student questions
    study_questions = [
        "What is the difference between supervised and unsupervised learning?",
        "How do neural networks work?",
        "Can you explain deep learning with a simple example?",
        "What are some practical applications of NLP?",
        "How is reinforcement learning different from other ML approaches?"
    ]

    print("📚 Learning Session Starting...\n")

    for i, question in enumerate(study_questions, 1):
        print(f"Question {i}: {question}")
        result = await orchestrator.run_agent("learning_assistant", question)
        print(f"Answer: {result['result']}")
        print(f"Sources used: {len(result.get('source_documents', []))}")
        print("-" * 60 + "\n")

    await orchestrator.cleanup_all()


async def monitoring_dashboard_example():
    """Example: System monitoring with reactive agent"""
    print("=== System Monitoring Dashboard Example ===\n")

    # Setup monitoring agent
    config = (ConfigBuilder("monitor", AgentType.REACTIVE)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.2)
              .with_system_message(
        "You are a system monitoring agent. Analyze system events and provide "
        "appropriate responses and recommendations."
    )
              .build())

    orchestrator = AgentOrchestrator()
    monitor_agent = AgentFactory.create_agent(config)
    await orchestrator.register_agent(monitor_agent)

    # Setup event handlers
    async def handle_critical_alert(data):
        print(f"🚨 CRITICAL ALERT: {data}")
        print("📞 Notifying on-call engineer...")
        print("📧 Sending escalation email...")

    async def handle_performance_warning(data):
        print(f"⚠️  PERFORMANCE WARNING: {data}")
        print("📈 Logging metrics...")

    async def handle_security_event(data):
        print(f"🔒 SECURITY EVENT: {data}")
        print("🔍 Initiating security scan...")

    # Register event handlers
    monitor_agent.add_trigger("critical", handle_critical_alert)
    monitor_agent.add_trigger("performance", handle_performance_warning)
    monitor_agent.add_trigger("security", handle_security_event)

    # Start monitoring loop
    monitor_task = asyncio.create_task(monitor_agent.start_event_loop())

    # Simulate system events
    system_events = [
        ("performance", "CPU usage at 85% for 5 minutes"),
        ("critical", "Database connection failed"),
        ("security", "Multiple failed login attempts detected"),
        ("performance", "Memory usage approaching 90%"),
        ("info", "System backup completed successfully")
    ]

    print("🖥️  System Monitoring Active...\n")

    for event_type, event_data in system_events:
        await monitor_agent.emit_event(event_type, event_data)
        await asyncio.sleep(1)  # Small delay between events

    # Let events process
    await asyncio.sleep(2)

    # Stop monitoring
    monitor_agent.stop_event_loop()
    await monitor_task

    await orchestrator.cleanup_all()


# =====================================================================
# MAIN EXECUTION
# =====================================================================

async def main():
    """Run all usage examples"""
    print("🚀 LangChain Agent Framework - Real-World Examples\n")
    print("=" * 60)

    # Set OpenAI API key (you'll need to set this)
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set. Some examples may fail.")
        print("Set your API key: export OPENAI_API_KEY='your-key-here'")
        print("=" * 60 + "\n")

    examples = [
        ("Customer Support Agent", customer_support_agent_example),
        ("Data Analyst Agent", data_analyst_agent_example),
        ("Content Creation Pipeline", content_creation_pipeline_example),
        ("Personal Assistant", personal_assistant_example),
        ("Learning Assistant", learning_assistant_example),
        ("System Monitoring Dashboard", monitoring_dashboard_example),
    ]

    for name, example_func in examples:
        try:
            print(f"\n{'=' * 60}")
            print(f"Running: {name}")
            print('=' * 60)
            await example_func()
            print(f"✅ {name} completed successfully!")

        except Exception as e:
            print(f"❌ {name} failed: {str(e)}")
            if "openai" in str(e).lower() or "api" in str(e).lower():
                print("💡 This error might be due to missing API keys")

        print("\n" + "=" * 60)
        await asyncio.sleep(1)  # Brief pause between examples

    print("\n🎉 All examples completed!")
    print("\n📝 Files created during examples:")
    created_files = [
        "agent_data.db", "todo.txt", "user_analysis.txt",
        "ai_healthcare_article.txt", "./learning_db/", "./chroma_db/"
    ]
    for file in created_files:
        if Path(file).exists():
            print(f"  ✅ {file}")


if __name__ == "__main__":
    # Setup logging
    import logging

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Run all examples
    asyncio.run(main())