# Agent Instructions

- Read [the design document](references/DesignDocument.md) before changing the project. Update it in the same commit when a change affects a design decision, contract, or workflow.
- Use four-space Python indentation, `snake_case` for functions and modules, and `UPPER_CASE` for constants. Follow existing type hints.
- Run `python -m compileall -q src` for Python changes and follow the relevant verification steps in the design document. Report checks you could not run.
- Create or update one Markdown log per work session in [references/logs](references/logs/). Use `YYYY-MM-DD-short-topic.md` and add a numeric suffix if that name is already in use for another session. Record each change, the reasons for any decisions, verification results, and remaining work. Include the relevant log update in each commit.
- Review the staged diff and stage only files that belong to the change. Keep pre-existing user edits and private or generated artifacts out of the commit.
- Commit each completed change and push it to the GitHub remote before starting the next change. Use short commit subjects. Verify that both the author and committer use Julian Zim’s existing Git identity (`Julian Zim <julian.zimmermann.tue@gmail.com>`). Preserve the repository's history and report any blocker to committing or pushing.
- In pull requests, summarize the change, list the checks run, and link related issues when available.
