"""
Production-ready chat application example using Claude Skills toolkit.

This module demonstrates how to build a conversational AI chat application
using the claude-skills toolkit with proper error handling, logging, and
user experience features.
"""

import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_client import LLMClient, LLMConfig
from chains import ConversationChain, ChainConfig


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("chat_app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ChatSession:
    """Manages a single chat session with conversation history and context."""
    
    def __init__(
        self,
        session_id: str,
        llm_client: LLMClient,
        max_history: int = 50
    ) -> None:
        """
        Initialize a new chat session.
        
        Args:
            session_id: Unique identifier for this session
            llm_client: LLM client instance for generating responses
            max_history: Maximum number of messages to keep in history
        """
        self.session_id = session_id
        self.llm_client = llm_client
        self.max_history = max_history
        self.messages: List[Dict[str, str]] = []
        self.created_at = datetime.now()
        self.last_activity = self.created_at
        
        # Initialize conversation chain
        chain_config = ChainConfig(
            temperature=0.7,
            max_tokens=2000,
            system_prompt=self._get_system_prompt()
        )
        self.conversation_chain = ConversationChain(llm_client, chain_config)
        
        logger.info(f"Created new chat session: {session_id}")
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the chat assistant."""
        return """You are Claude, an AI assistant created by Anthropic. You are helpful, harmless, and honest.

Key guidelines:
- Provide clear, accurate, and helpful responses
- Be conversational and engaging while maintaining professionalism
- If you're unsure about something, acknowledge the uncertainty
- Respect user privacy and don't store personal information
- Format responses using markdown when appropriate for better readability

Current conversation context: This is an interactive chat session where you should maintain context from previous messages."""
    
    async def add_message(self, role: str, content: str) -> None:
        """
        Add a message to the conversation history.
        
        Args:
            role: The role of the message sender ('user' or 'assistant')
            content: The message content
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        self.messages.append(message)
        self.last_activity = datetime.now()
        
        # Trim history if it exceeds max_history
        if len(self.messages) > self.max_history:
            # Keep the first message (usually system prompt) and trim from the middle
            self.messages = [self.messages[0]] + self.messages[-(self.max_history-1):]
            logger.debug(f"Trimmed conversation history to {self.max_history} messages")
    
    async def get_response(self, user_input: str) -> str:
        """
        Get AI response for user input.
        
        Args:
            user_input: The user's message
            
        Returns:
            The AI assistant's response
            
        Raises:
            Exception: If there's an error generating the response
        """
        try:
            # Add user message to history
            await self.add_message("user", user_input)
            
            # Get response from conversation chain
            response = await self.conversation_chain.process(
                user_input,
                context={"conversation_history": self.messages[:-1]}  # Exclude current message
            )
            
            # Add assistant response to history
            await self.add_message("assistant", response)
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            error_message = "I apologize, but I encountered an error processing your request. Please try again."
            await self.add_message("assistant", error_message)
            return error_message
    
    def get_session_info(self) -> Dict[str, any]:
        """Get information about the current session."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "message_count": len(self.messages),
            "duration_minutes": (datetime.now() - self.created_at).total_seconds() / 60
        }


class ChatApp:
    """Main chat application class with CLI interface."""
    
    def __init__(self) -> None:
        """Initialize the chat application."""
        self.console = Console()
        self.sessions: Dict[str, ChatSession] = {}
        self.current_session: Optional[ChatSession] = None
        self.llm_client: Optional[LLMClient] = None
        
    async def initialize(self, api_key: Optional[str] = None, model: str = "claude-3-sonnet-20240229") -> None:
        """
        Initialize the LLM client and create a new session.
        
        Args:
            api_key: Anthropic API key (if not provided, will look for env var)
            model: Model name to use for chat
        """
        try:
            # Initialize LLM client
            config = LLMConfig(
                model=model,
                api_key=api_key,
                temperature=0.7,
                max_tokens=2000
            )
            self.llm_client = LLMClient(config)
            
            # Create initial session
            session_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.current_session = ChatSession(session_id, self.llm_client)
            self.sessions[session_id] = self.current_session
            
            logger.info("Chat application initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize chat application: {e}")
            raise
    
    def display_welcome(self) -> None:
        """Display welcome message and instructions."""
        welcome_text = """
# Welcome to Claude Skills Chat App! 🤖

This is an interactive chat application powered by Claude AI.

## Available Commands:
- `/help` - Show this help message
- `/new` - Start a new chat session
- `/history` - Show conversation history
- `/sessions` - List all sessions
- `/switch <session_id>` - Switch to a different session
- `/info` - Show current session information
- `/clear` - Clear the screen
- `/quit` or `/exit` - Exit the application

## Tips:
- Use **Ctrl+C** to interrupt at any time
- Messages support **markdown formatting**
- Your conversation history is maintained within each session

Start chatting by typing your message below!
        """
        
        self.console.print(Panel(Markdown(welcome_text), title="Claude Skills Chat", border_style="blue"))
    
    def display_session_info(self) -> None:
        """Display information about the current session."""
        if not self.current_session:
            self.console.print("[red]No active session[/red]")
            return
        
        info = self.current_session.get_session_info()
        info_text = f"""
**Session ID:** {info['session_id']}
**Created:** {info['created_at']}
**Last Activity:** {info['last_activity']}
**Messages:** {info['message_count']}
**Duration:** {info['duration_minutes']:.1f} minutes
        """
        
        self.console.print(Panel(Markdown(info_text), title="Session Info", border_style="green"))
    
    def display_history(self, limit: int = 10) -> None:
        """
        Display conversation history.
        
        Args:
            limit: Maximum number of recent messages to show
        """
        if not self.current_session or not self.current_session.messages:
            self.console.print("[yellow]No conversation history[/yellow]")
            return
        
        messages = self.current_session.messages[-limit:]
        
        self.console.print(f"\n[bold]Recent Conversation History (last {len(messages)} messages):[/bold]")
        
        for msg in messages:
            if msg["role"] == "user":
                self.console.print(f"\n[bold blue]You:[/bold blue] {msg['content']}")
            elif msg["role"] == "assistant":
                self.console.print(f"\n[bold green]Claude:[/bold green]")
                self.console.print(Markdown(msg['content']))
    
    def list_sessions(self) -> None:
        """List all available sessions."""
        if not self.sessions:
            self.console.print("[yellow]No sessions available[/yellow]")
            return
        
        self.console.print("\n[bold]Available Sessions:[/bold]")
        for session_id, session in self.sessions.items():
            status = "🟢 Active" if session == self.current_session else "⚪ Inactive"
            info = session.get_session_info()
            self.console.print(f"{status} {session_id} - {info['message_count']} messages")
    
    async def create_new_session(self) -> None:
        """Create a new chat session."""
        session_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_session = ChatSession(session_id, self.llm_client)
        self.sessions[session_id] = self.current_session
        
        self.console.print(f"[green]Created new session: {session_id}[/green]")
    
    def switch_session(self, session_id: str) -> None:
        """
        Switch to a different session.
        
        Args:
            session_id: ID of the session to switch to
        """
        if session_id in self.sessions:
            self.current_session = self.sessions[session_id]
            self.console.print(f"[green]Switched to session: {session_id}[/green]")
        else:
            self.console.print(f"[red]Session not found: {session_id}[/red]")
    
    async def process_command(self, command: str) -> bool:
        """
        Process a chat command.
        
        Args:
            command: The command to process
            
        Returns:
            True if the application should continue, False if it should exit
        """
        command = command.strip().lower()
        
        if command in ['/quit', '/exit']:
            return False
        elif command == '/help':
            self.display_welcome()
        elif command == '/new':
            await self.create_new_session()
        elif command == '/history':
            self.display_history()
        elif command == '/sessions':
            self.list_sessions()
        elif command == '/info':
            self.display_session_info()
        elif command == '/clear':
            self.console.clear()
        elif command.startswith('/switch '):
            session_id = command[8:].strip()
            self.switch_session(session_id)
        else:
            self.console.print(f"[red]Unknown command: {command}[/red]")
            self.console.print("Type [bold]/help[/bold] for available commands")
        
        return True
    
    async def chat_loop(self) -> None:
        """Main chat interaction loop."""
        self.display_welcome()
        
        try:
            while True:
                # Get user input
                user_input = Prompt.ask(
                    "\n[bold blue]You[/bold blue]",
                    default="",
                    show_default=False
                ).strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith('/'):
                    should_continue = await self.process_command(user_input)
                    if not should_continue:
                        break
                    continue
                
                # Get AI response
                self.console.print("\n[bold green]Claude:[/bold green]")
                
                with self.console.status("[bold green]Thinking...", spinner="dots"):
                    response = await self.current_session.get_response(user_input)
                
                # Display response
                self.console.print(Markdown(response))
                
        except KeyboardInterrupt:
            self.console.print("\n\n[yellow]Chat interrupted by user[/yellow]")
        except Exception as e:
            self.console.print(f"\n[red]An error occurred: {e}[/red]")
            logger.error(f"Error in chat loop: {e}")
        finally:
            self.console.print("\n[bold]Thanks for using Claude Skills Chat! 👋[/bold]")


@click.command()
@click.option(
    '--api-key',
    help='Anthropic API key (or set ANTHROPIC_API_KEY env var)',
    default=None
)
@click.option(
    '--model',
    help='Claude model to use',
    default='claude-3-sonnet-20240229',
    show_default=True
)
@click.option(
    '--debug',
    is_flag=True,
    help='Enable debug logging'
)
async def main(api_key: Optional[str], model: str, debug: bool) -> None:
    """
    Claude Skills Chat Application
    
    An interactive chat interface powered by Claude AI with conversation
    management, history tracking, and rich formatting.
    """
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    app = ChatApp()
    
    try:
        await app.initialize(api_key=api_key, model=model)
        await app.chat_loop()
    except Exception as e:
        console = Console()
        console.print(f"[red]Failed to start chat application: {e}[/red]")
        logger.error(f"Application startup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Example usage for testing
    if len(sys.argv) == 1:
        # Run with default parameters if no CLI args provided
        asyncio.run(main(api_key=None, model="claude-3-sonnet-20240229", debug=False))
    else:
        # Use click CLI
        asyncio.run(main())


# Example usage in code:
"""
# Basic usage example:
async def example_usage():
    app = ChatApp()
    await app.initialize()
    
    # Programmatic interaction
    session = app.current_session
    response = await session.get_response("Hello, how are you?")
    print(response)
    
    # Get session info
    info = session.get_session_info()
    print(f"Session has {info['message_count']} messages")

# Run the example
# asyncio.run(example_usage())
"""
```

This production-ready chat application includes:

1. **Full Chat Management**: Session handling, conversation history, and context maintenance
2. **Rich CLI Interface**: Using `rich` library for beautiful formatting and markdown support
3. **Command System**: Built