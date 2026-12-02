# Contributing

This is a research prototype. Small, focused changes are welcome.

## Set up

Follow [Install](README.md#install) in the README.

## Before you open a pull request

1. Run `python -m pytest`.
2. Add or update tests for the behaviour that you change. Do not weaken a test to make it pass.
3. Keep tests offline. A test that needs a private file or service must skip when it is absent.
4. If you change commands or environment variables, update the README and `.env.example`.
5. If you fix an item under [Limitations](README.md#limitations), remove it there.

## Do not commit

- API keys, tokens, cookies or browser profiles.
- Databases, downloaded documents, or text from licensed sources.
- Case material that you do not have the right to publish.
- Personal data, or paths from your own computer.

## Style

Follow the style of the code around your change. Use `snake_case` for functions and `PascalCase` for classes. Read paths and credentials from `corpus_synthesis.config` or environment variables.
