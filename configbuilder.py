from langchain_agent_layer import (
    AgentConfig, AgentType, LLMProvider,
     ConfigBuilder,
)
from langchain.tools import BaseTool
from langchain.callbacks.base import AsyncCallbackHandler
from typing import Any, Dict, List, Optional, Union, AsyncIterator, Callable
import logging

class ConfigBuilder:
    """Enhanced builder class for creating agent configurations with validation"""

    def __init__(self, name: str, agent_type: AgentType):
        if not name or not isinstance(name, str):
            raise ValueError("Agent name must be a non-empty string")

        self.config = AgentConfig(
            name=name,
            agent_type=agent_type,
            llm_provider=LLMProvider.OPENAI
        )
        self._validation_rules = []

    def with_llm(self, provider: LLMProvider, **kwargs) -> 'ConfigBuilder':
        """Configure LLM settings with validation"""
        if not isinstance(provider, LLMProvider):
            raise ValueError("Provider must be an LLMProvider enum")

        self.config.llm_provider = provider
        self.config.llm_config = kwargs

        # Add provider-specific validation
        if provider == LLMProvider.OPENAI:
            self._validation_rules.append(self._validate_openai_config)
        elif provider == LLMProvider.ANTHROPIC:
            self._validation_rules.append(self._validate_anthropic_config)

        return self

    def with_memory(self, memory_type: str = "buffer", **kwargs) -> 'ConfigBuilder':
        """Configure memory settings"""
        memory_config = {"type": memory_type}
        memory_config.update(kwargs)
        self.config.memory_config = memory_config
        return self

    def with_retriever(self, retriever_type: str = "chroma", **kwargs) -> 'ConfigBuilder':
        """Configure retriever settings"""
        retriever_config = {"type": retriever_type}
        retriever_config.update(kwargs)
        self.config.retriever_config = retriever_config
        return self

    def with_tools(self, tools: List[BaseTool]) -> 'ConfigBuilder':
        """Add tools to the configuration with validation"""
        if not isinstance(tools, list):
            raise ValueError("Tools must be a list")

        for tool in tools:
            if not isinstance(tool, BaseTool):
                raise ValueError(f"All tools must inherit from BaseTool, got {type(tool)}")

        self.config.tools = tools
        return self

    def with_callbacks(self, callbacks: List[AsyncCallbackHandler]) -> 'ConfigBuilder':
        """Add callbacks to the configuration with validation"""
        if not isinstance(callbacks, list):
            raise ValueError("Callbacks must be a list")

        for callback in callbacks:
            if not isinstance(callback, AsyncCallbackHandler):
                raise ValueError(f"All callbacks must inherit from AsyncCallbackHandler")

        self.config.callbacks = callbacks
        return self

    def with_system_message(self, message: str) -> 'ConfigBuilder':
        """Set system message with validation"""
        if not isinstance(message, str):
            raise ValueError("System message must be a string")

        self.config.system_message = message
        return self

    def verbose(self, enabled: bool = True) -> 'ConfigBuilder':
        """Enable verbose mode"""
        self.config.verbose = enabled
        return self

    def max_iterations(self, iterations: int) -> 'ConfigBuilder':
        """Set maximum iterations with validation"""
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("Max iterations must be a positive integer")

        self.config.max_iterations = iterations
        return self

    def with_temperature(self, temperature: float) -> 'ConfigBuilder':
        """Set LLM temperature"""
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")

        if not self.config.llm_config:
            self.config.llm_config = {}
        self.config.llm_config['temperature'] = temperature
        return self

    def with_model(self, model_name: str) -> 'ConfigBuilder':
        """Set LLM model name"""
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name must be a non-empty string")

        if not self.config.llm_config:
            self.config.llm_config = {}
        self.config.llm_config['model_name'] = model_name
        return self

    def with_max_tokens(self, max_tokens: int) -> 'ConfigBuilder':
        """Set maximum tokens"""
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("Max tokens must be a positive integer")

        if not self.config.llm_config:
            self.config.llm_config = {}
        self.config.llm_config['max_tokens'] = max_tokens
        return self

    def _validate_openai_config(self) -> List[str]:
        """Validate OpenAI-specific configuration"""
        issues = []
        llm_config = self.config.llm_config

        if not llm_config.get('model_name'):
            issues.append("OpenAI provider requires 'model_name' in llm_config")

        # Validate model name
        valid_openai_models = [
            'gpt-4', 'gpt-4-turbo', 'gpt-4-turbo-preview',
            'gpt-3.5-turbo', 'gpt-3.5-turbo-16k'
        ]
        model_name = llm_config.get('model_name', '')
        if model_name and not any(valid_model in model_name for valid_model in valid_openai_models):
            issues.append(f"Unknown OpenAI model: {model_name}")

        return issues

    def _validate_anthropic_config(self) -> List[str]:
        """Validate Anthropic-specific configuration"""
        issues = []
        llm_config = self.config.llm_config

        if not llm_config.get('model_name'):
            issues.append("Anthropic provider requires 'model_name' in llm_config")

        return issues

    def _validate_agent_type_requirements(self) -> List[str]:
        """Validate agent type specific requirements"""
        issues = []

        if self.config.agent_type == AgentType.TOOL_USING and not self.config.tools:
            issues.append("TOOL_USING agent type requires at least one tool")

        if self.config.agent_type == AgentType.RETRIEVAL_QA and not self.config.retriever_config:
            issues.append("RETRIEVAL_QA agent type requires retriever configuration")

        return issues

    def validate(self) -> List[str]:
        """Validate the current configuration and return list of issues"""
        issues = []

        # Run all validation rules
        for rule in self._validation_rules:
            issues.extend(rule())

        # Validate agent type requirements
        issues.extend(self._validate_agent_type_requirements())

        return issues

    def build(self, strict: bool = True) -> AgentConfig:
        """Build the configuration with optional strict validation"""
        if strict:
            issues = self.validate()
            if issues:
                raise ValueError(f"Configuration validation failed:\n" + "\n".join(f"- {issue}" for issue in issues))

        return self.config

    def build_with_warnings(self) -> AgentConfig:
        """Build configuration and log warnings for any issues"""
        issues = self.validate()
        if issues:
            logger = logging.getLogger(__name__)
            logger.warning("Configuration issues found:")
            for issue in issues:
                logger.warning(f"- {issue}")

        return self.config

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ConfigBuilder':
        """Create ConfigBuilder from dictionary configuration"""
        name = config_dict.get('name')
        agent_type_str = config_dict.get('agent_type')

        if not name:
            raise ValueError("Configuration must include 'name'")
        if not agent_type_str:
            raise ValueError("Configuration must include 'agent_type'")

        # Convert string to enum
        try:
            agent_type = AgentType(agent_type_str)
        except ValueError:
            raise ValueError(f"Invalid agent_type: {agent_type_str}")

        builder = cls(name, agent_type)

        # Configure LLM
        if 'llm_provider' in config_dict:
            try:
                provider = LLMProvider(config_dict['llm_provider'])
                llm_config = config_dict.get('llm_config', {})
                builder.with_llm(provider, **llm_config)
            except ValueError:
                raise ValueError(f"Invalid llm_provider: {config_dict['llm_provider']}")

        # Configure other settings
        if 'memory_config' in config_dict:
            builder.config.memory_config = config_dict['memory_config']

        if 'retriever_config' in config_dict:
            builder.config.retriever_config = config_dict['retriever_config']

        if 'system_message' in config_dict:
            builder.with_system_message(config_dict['system_message'])

        if 'verbose' in config_dict:
            builder.verbose(config_dict['verbose'])

        if 'max_iterations' in config_dict:
            builder.max_iterations(config_dict['max_iterations'])

        return builder

    def to_dict(self) -> Dict[str, Any]:
        """Convert current configuration to dictionary"""
        return {
            'name': self.config.name,
            'agent_type': self.config.agent_type.value,
            'llm_provider': self.config.llm_provider.value,
            'llm_config': self.config.llm_config,
            'memory_config': self.config.memory_config,
            'retriever_config': self.config.retriever_config,
            'system_message': self.config.system_message,
            'verbose': self.config.verbose,
            'max_iterations': self.config.max_iterations,
            'tools': [tool.name for tool in self.config.tools],
            'callbacks': [type(cb).__name__ for cb in self.config.callbacks]
        }

    def save_to_file(self, file_path: str) -> None:
        """Save configuration to JSON file"""
        import json

        config_dict = self.to_dict()
        with open(file_path, 'w') as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def load_from_file(cls, file_path: str) -> 'ConfigBuilder':
        """Load configuration from JSON file"""
        import json

        with open(file_path, 'r') as f:
            config_dict = json.load(f)

        return cls.from_dict(config_dict)