# 🚀 Claude Skills Starter Kit

**Ready-to-use toolkit for building powerful Claude AI workflows and skills**

<div align="center">

[![Join The Agentic Advantage](https://img.shields.io/badge/JOIN-The_Agentic_Advantage-blue?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

*Want to build real projects? Join builders who ship.*

</div>

---

## ⚡ Quick Start

Get up and running in 3 steps:

```bash
# 1. Clone and navigate
git clone https://github.com/yourusername/claude-skills-starter-kit.git
cd claude-skills-starter-kit

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the chat app
python examples/chat_app.py
```

## 🎯 What You Get

This isn't just another collection of links. This is **working code** you can use immediately:

- **LLM Client** - Clean interface to Claude API
- **Chain Builder** - Create complex AI workflows
- **RAG System** - Add knowledge to your Claude apps
- **Working Examples** - Chat app and document Q&A ready to run

## 📁 Project Structure

```
claude-skills-starter-kit/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── llm_client.py        # Claude API wrapper
│   ├── chains.py            # Workflow chains and prompts
│   └── embeddings.py        # Vector embeddings for RAG
├── examples/
│   ├── chat_app.py          # Interactive chat interface
│   └── rag_example.py       # Document Q&A system
└── requirements.txt         # Dependencies
```

### Core Files Explained

**`src/llm_client.py`** - Your gateway to Claude
```python
from src.llm_client import ClaudeClient

client = ClaudeClient(api_key="your-key")
response = client.chat("Explain quantum computing simply")
```

**`src/chains.py`** - Build complex workflows
```python
from src.chains import create_analysis_chain

chain = create_analysis_chain()
result = chain.run({"text": "Your data here", "task": "summarize"})
```

**`src/embeddings.py`** - Add knowledge to Claude
```python
from src.embeddings import EmbeddingStore

store = EmbeddingStore()
store.add_documents(["doc1.txt", "doc2.txt"])
relevant_docs = store.search("your question")
```

## 🛠️ Working Examples

### 1. Chat App (`examples/chat_app.py`)

A complete chat interface with Claude:

```python
python examples/chat_app.py
```

Features:
- Interactive conversation
- Message history
- Custom system prompts
- Streaming responses

### 2. RAG Example (`examples/rag_example.py`)

Document Q&A system:

```python
python examples/rag_example.py
```

Features:
- Upload documents
- Semantic search
- Context-aware answers
- Source citations

## ⚙️ Configuration

### Environment Setup

Create a `.env` file:

```env
ANTHROPIC_API_KEY=your_claude_api_key_here
OPENAI_API_KEY=your_openai_key_for_embeddings  # Optional
```

### API Keys

1. **Claude API**: Get yours at [console.anthropic.com](https://console.anthropic.com)
2. **OpenAI API**: For embeddings at [platform.openai.com](https://platform.openai.com)

### Custom Configuration

```python
# src/config.py
CLAUDE_MODEL = "claude-3-sonnet-20240229"
MAX_TOKENS = 4000
TEMPERATURE = 0.7
EMBEDDING_MODEL = "text-embedding-ada-002"
```

## 🔧 Usage Examples

### Basic Claude Chat

```python
from src.llm_client import ClaudeClient

client = ClaudeClient()
response = client.chat(
    message="Write a Python function to calculate fibonacci numbers",
    system_prompt="You are a helpful coding assistant"
)
print(response)
```

### Building a Custom Chain

```python
from src.chains import Chain

# Create a research chain
research_chain = Chain([
    "Analyze this topic: {topic}",
    "Find 3 key insights about: {analysis}",
    "Write a summary with actionable takeaways: {insights}"
])

result = research_chain.run({"topic": "AI in healthcare"})
```

### Document Q&A

```python
from src.embeddings import EmbeddingStore
from src.llm_client import ClaudeClient

# Setup
store = EmbeddingStore()
store.add_documents(["research_paper.pdf", "notes.txt"])
client = ClaudeClient()

# Query
question = "What are the main findings?"
context = store.search(question, top_k=3)
answer = client.chat(f"Based on this context: {context}\n\nQuestion: {question}")
```

## 🚨 Troubleshooting

### Common Issues

**API Key Errors**
```
Error: Authentication failed
Solution: Check your .env file and API key validity
```

**Import Errors**
```
Error: ModuleNotFoundError
Solution: Run `pip install -r requirements.txt` from project root
```

**Rate Limiting**
```
Error: Rate limit exceeded
Solution: Add delays between requests or upgrade your API plan
```

### Debug Mode

Enable verbose logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

from src.llm_client import ClaudeClient
client = ClaudeClient(debug=True)
```

### Performance Tips

1. **Batch requests** when possible
2. **Cache responses** for repeated queries
3. **Use streaming** for long responses
4. **Optimize prompts** to reduce token usage

## 📚 What's Next?

- [ ] Add more example skills
- [ ] Web interface with Streamlit
- [ ] Database integration
- [ ] Multi-agent workflows
- [ ] Custom tool integrations

## 🤝 Contributing

Found a bug? Want to add a skill? PRs welcome!

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/AmazingSkill`)
3. Commit changes (`git commit -m 'Add AmazingSkill'`)
4. Push to branch (`git push origin feature/AmazingSkill`)
5. Open a Pull Request

## 📄 License

MIT License - build whatever you want!

---

<div align="center">

## Ready to Build Something Real?

This starter kit gets you started, but **shipping requires more than code**.

**[The Agentic Advantage](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)** is where serious builders:

- Get **weekly implementation guides** (not theory)
- Access **proven templates** that actually work
- Connect with **builders who ship**, not talkers
- Learn the **money-making patterns** others miss

[![Join Now](https://img.shields.io/badge/JOIN-The%20Agentic%20Advantage-green?style=for-the-badge)](https://www.skool.com/ai-elite-9507/about?ref=67521860944147018da6145e3db6e51c)

**Stop collecting tools. Start building.**

</div>