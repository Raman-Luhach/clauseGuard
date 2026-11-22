"""The interactive assistant on top of the classifiers: missing-protection check, question
answering with citations, document comparison, action suggestions and the agent.

The fine-tuned classifiers stay the source of truth for risk. Everything here either uses
their labels (protections, comparison) or retrieves clauses and lets a language model word an
answer from them (Q&A, agent); the model never decides on its own whether a clause is risky.
"""
