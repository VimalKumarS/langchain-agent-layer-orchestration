
import asyncio
from langchain_agent_layer import AgentFactory, AgentType, LLMProvider
from configbuilder import ConfigBuilder


async def quick_start():
    # Create configuration
    config = (ConfigBuilder("my_chatbot", AgentType.CONVERSATIONAL)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-3.5-turbo", temperature=0.7)
              .build())

    # Create and initialize agent
    agent = AgentFactory.create_agent(config)
    await agent.initialize()

    # Chat with the agent
    response = await agent.arun("Hello, how can you help me today?")
    print(response)


# Run it
asyncio.run(quick_start())

from langchain.tools import BaseTool


class WeatherTool(BaseTool):
    name = "get_weather"
    description = "Get current weather for a location"

    def _run(self, location: str) -> str:
        return f"The weather in {location} is sunny, 72°F"

    async def _arun(self, location: str) -> str:
        return self._run(location)


async def tool_agent_example():
    config = (ConfigBuilder("weather_bot", AgentType.TOOL_USING)
              .with_llm(LLMProvider.OPENAI, model_name="gpt-4")
              .with_tools([WeatherTool()])
              .build())

    agent = AgentFactory.create_agent(config)
    await agent.initialize()

    response = await agent.arun("What's the weather like in New York?")
    print(response)


asyncio.run(tool_agent_example())


