"""Tool-calling loop over the MCP vision tools and action tools.

Uses the `openai` client with LLM_BASE_URL / LLM_API_KEY / LLM_MODEL from .env, so the same
code runs on Groq, Gemini, OpenRouter or a local Ollama. On any LLM error (or LLM_ENABLED=false)
the rule-based planner in `agent.policy` takes over.
"""
