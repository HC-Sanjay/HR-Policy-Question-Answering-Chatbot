# HR-Policy-Question-Answering-Chatbot

##  HR policy chatbot

### Workflow

1. Read every PDF under ` Policies`, keeping its file name and page number.
2. Split pages into overlapping chunks. Create or reuse a Chroma vector collection based on the policy contents and embedding settings.
3. Build a BM25 keyword index from the same chunks.
4. Rewrite follow-up questions using recent conversation history, then search both indexes. Combine their rankings using reciprocal rank fusion.
5. Send the most relevant excerpts and recent history to the language model. The answer should cite the policy file and page.
6. Save completed exchanges to `chat_history.json` and reload them on the next run. The latest 20 messages are sent to the model.
