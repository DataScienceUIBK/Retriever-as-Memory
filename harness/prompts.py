"""Every fixed text that the agent sends to the LLM.

QUESTION, QUESTION_SEARCH_ONLY and the tool descriptions are BrowseComp-Plus's own (MIT, github.com/texttron/BrowseComp-Plus).
COMPACT and SUMMARY_PREFIX are the context-compaction prompts of OpenAI Codex (Apache-2.0, github.com/openai/codex).
The notes around the restored items are in ram/context.py.
"""

QUESTION = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search and get_document tools provided. Please perform reasoning and use the tools step by step, in an interleaved manner. You may use the search and get_document tools multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

QUESTION_SEARCH_ONLY = QUESTION.replace(
    "using the search and get_document tools provided. Please perform reasoning and use the tools step by step",
    "using the search tool provided. Please perform reasoning and use the tool step by step",
).replace("You may use the search and get_document tools multiple times", "You may use the search tool multiple times")

SEARCH_DESCRIPTION = (
    "Perform a search on a knowledge source. Returns top-{k} hits with docid, score, and snippet. The snippet contains the "
    "document's contents (may be truncated based on token limits)."
)
DOCUMENT_DESCRIPTION = "Retrieve a full document by its docid."
READ_DESCRIPTION = (
    "Optional: what you are looking for in this document. A long document is shown as its start plus the passages most "
    "relevant to this query and your reasoning; call again with another query to read other parts."
)

# ---- verification and persistence: one fixed instruction each, at most once per question
VERIFY = (
    "Before you finish, check your answer. Go through every condition in the question one by one and name "
    "the document you read that confirms it. If any condition is not confirmed by a document you read, or "
    "you are not confident in your answer, keep researching: search with different queries and angles and "
    "read the documents, then give your final answer. If every condition is confirmed, give your final "
    "answer again. Use the required format (Explanation, Exact Answer, Confidence)."
)
PERSIST = (
    "Your stated confidence is below {n}%, and you have about {left} tool calls left. Do not stop yet. "
    "First write down which conditions of the question are still not confirmed by a document you read and "
    "which searches you already tried. Then keep researching from new angles: other distinctive details of "
    "the question, different key terms and synonyms, and documents you found but have not read. Do not "
    "repeat earlier queries. When you are done, give your final answer in the required format "
    "(Explanation, Exact Answer, Confidence)."
)

# ---- the last call of a question, when no room or no turn is left
FINAL = (
    "You have used up the context available for this question. Do not call any more tools. Based on the "
    "evidence you have found so far, give your final answer now in the required format (Explanation, "
    "Exact Answer, Confidence)."
)
FINAL_BRIEF = (
    " Keep the explanation short (at most 5 sentences), then give the Exact Answer and the Confidence; do not "
    "reason step by step here."
)
NO_TOOLS = (
    "Tools are disabled now: the tool call above was not run. Do not call any tools. Give your final "
    "answer now in the required format (Explanation, Exact Answer, Confidence)."
)
ANSWER_NOW = (
    "Do not search or plan any more: no more tool calls are possible. Write your final answer now in exactly "
    "this format: Explanation: (one or two sentences), Exact Answer: (your best answer), Confidence: (0% to "
    "100%). If you are not sure, give your best guess."
)
CUT_REPLY = (
    "[Your last reply reached the limit of {n:,} tokens per reply before it called a tool or gave an "
    "answer, so it was dropped. Keep your reasoning short: call a tool, or give your final answer.]"
)

# ---- the LLM-summary baseline
COMPACT = (
    "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that "
    "will resume the task.\n\nInclude:\n- Current progress and key decisions made\n- Important context, "
    "constraints, or user preferences\n- What remains to be done (clear next steps)\n- Any critical data, "
    "examples, or references needed to continue\n\nBe concise, structured, and focused on helping the "
    "next LLM seamlessly continue the work."
)
SUMMARY_PREFIX = (
    "Another language model started to solve this problem and produced a summary of its thinking "
    "process. You also have access to the state of the tools that were used by that language model. Use "
    "this to build on the work that has already been done and avoid duplicating work. Here is the summary "
    "produced by the other language model, use the information in this summary to assist with your own "
    "analysis:"
)
