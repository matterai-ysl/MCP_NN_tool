"""Entry point for running the MCP Neural Network Tool server."""

import asyncio

def main():
    """Main entry point for the package."""
    from .mcp_server import create_neural_network_server

    server = create_neural_network_server()
    asyncio.run(server.run())

if __name__ == "__main__":
    main()
