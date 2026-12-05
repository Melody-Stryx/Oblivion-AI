# Oblivion AI

Oblivion is intended to become a capable, persistent digital companion. Development starts with one requirement: a reliable chatbot that is easy to install and does not monopolize the computer.

## First release

The first release is planned as a lightweight Windows application:

- Download one installer.
- Install and launch.
- Start chatting immediately.
- No separate runtime, Python, Ollama, API key or manual model setup.
- The early version uses hosted inference and therefore requires an internet connection.
- The desktop client handles the interface and local conversation history; the hosted service handles model inference.

A later milestone will add local inference and offline operation. Keeping inference behind a replaceable interface means the chat application does not need to be rebuilt around a different provider.

Hosted inference requires operating a secure backend and incurs service and model-usage costs. Those costs must be accounted for before public release.

## Development

The capability priorities are tracked in [docs/ROADMAP.md](docs/ROADMAP.md). The first milestone's technical approach and acceptance tests are in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

The first unchecked roadmap item is reliable, natural conversation.