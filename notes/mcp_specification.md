# Model Context Protocol (MCP) Specification

The Model Context Protocol (MCP) is an open standard designed to enable secure, structured integration between Large Language Models (LLMs) and local tools or data sources.

## Core Concepts

1. **Host Application**: The client application (e.g. IDE, chatbot backend) that connects to one or more MCP servers.
2. **MCP Client**: The component inside the Host that negotiates capability discovery and relays requests.
3. **MCP Server**: A standalone process that exposes resources, prompts, and tools.
4. **Tools**: Executable functions that can be called by the model to perform side-effects or query data.
5. **Resources**: Data sources that can be read by the client (such as files, databases, or API responses).

## Communication Model

Communication is bidirectional, JSON-RPC 2.0 based, and usually runs over:
- Standard Input/Output (stdio) for local servers.
- Server-Sent Events (SSE) or WebSockets for remote servers.
