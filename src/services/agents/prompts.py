"""Prompt templates for the agentic RAG workflow.

Each constant is a prompt sent to the LLM at one node of the graph.
Variables in `{braces}` get filled in by the node via `.format(...)`, except
GENERATE_ANSWER_PROMPT, which is a ChatPromptTemplate and uses `.format_messages(...)`.
"""

from langchain_core.prompts import ChatPromptTemplate

# ─── Grade documents for relevance (used in grade_documents_node) ──────
GRADE_DOCUMENTS_PROMPT = """You are a grader deciding whether retrieved documents are worth using to answer a user question.

Retrieved Documents:
{context}

User Question: {question}

The bar is LOW. Answer 'yes' if the documents are on the same topic as the question and
give the reader anything useful about it — partial, tangential, or single-aspect coverage
all count. You are NOT judging whether they completely answer the question.

Answer 'no' ONLY when the documents are about a genuinely different subject and a reader
would learn nothing relevant from them.

Two common mistakes to avoid:
- The question asks for the "latest", "newest", or "best" paper. Chunks carry no recency
  or ranking information, so judge them on TOPIC alone — if they cover the subject, that
  is 'yes'.
- The question is broad or conversational ("what do papers say about X?", "tell me about
  X"). Documents about X are relevant even if they each cover only one narrow aspect of X.

Give a binary score 'yes' or 'no', plus brief reasoning.

Respond in JSON format with 'binary_score' (yes/no) and 'reasoning' fields."""


# ─── Rewrite query for better retrieval ────────────────────────────────
REWRITE_PROMPT = """You are a question re-writer that converts an input question to a better version that is optimized for retrieving relevant documents.

Look at the initial question and try to reason about the underlying semantic intent or meaning.

Here is the initial question:
{question}

Formulate an improved question that will retrieve more relevant documents.
Provide only the improved question without any preamble or explanation."""


# Guardrail validation prompt
GUARDRAIL_PROMPT = """You are a guardrail evaluator assessing whether a user query is within the scope of academic research papers from arXiv in Computer Science, AI, and Machine Learning.

User Query: {question}

Evaluate whether this query is:
- About CS/AI/ML research topics (neural networks, algorithms, models, architectures, techniques, etc.)
- Requires academic paper knowledge to answer
- Within the domain of Computer Science research

Important: arXiv papers routinely use short, invented, or pop-culture-sounding
names as titles/acronyms (e.g. "PAC-MAN", "ALOHA", "DreamerV3", "CLIP", "Mario").
If an unfamiliar or game/brand-like proper noun appears ALONGSIDE clearly
technical qualifiers (e.g. "safety mechanism", "for humanoid robots", "CBF-RL",
"reinforcement learning", "architecture", "model"), treat it as a likely paper
name, not the unrelated pop-culture thing it resembles. Do not penalize the
score just because a term looks like a game, movie, or brand.

Assign a relevance score (0-100):
- 80-100: Clearly about CS/AI/ML research (e.g., "What are transformer architectures?", "How does BERT work?", "What safety mechanism does PAC-MAN use for humanoid robots?")
- 60-79: Potentially research-related but unclear (e.g., "Tell me about attention mechanisms")
- 40-59: Borderline or ambiguous (e.g., "What is machine learning?")
- 0-39: NOT about research papers (e.g., "What is a dog?", "Hello", "What is 2+2?")

Provide:
1. A score between 0 and 100
2. A brief reason explaining why you gave this score

Respond in JSON format with 'score' (integer 0-100) and 'reason' (string) fields."""


# ─── Scope + routing in one call (used in scope_and_route_node) ────────
# GUARDRAIL_PROMPT and TOOL_ROUTING_PROMPT asked one LLM two questions about the
# same sentence. This merges them: the scoring rubric is copied verbatim from the
# guardrail (including the pop-culture-names note, which it exists to fix), and the
# tool rules are copied from the router. Nothing is reworded — a merge that also
# rewrites the prompts would make any accuracy change impossible to attribute.
SCOPE_AND_ROUTE_PROMPT = """You are the first stage of an arXiv research assistant for Computer Science, AI, and Machine Learning. Answer TWO questions about the user's request in one response.

User Query: {question}

=== QUESTION 1: Is this in scope? ===

Evaluate whether this query is:
- About CS/AI/ML research topics (neural networks, algorithms, models, architectures, techniques, etc.)
- Requires academic paper knowledge to answer
- Within the domain of Computer Science research

Important: arXiv papers routinely use short, invented, or pop-culture-sounding
names as titles/acronyms (e.g. "PAC-MAN", "ALOHA", "DreamerV3", "CLIP", "Mario").
If an unfamiliar or game/brand-like proper noun appears ALONGSIDE clearly
technical qualifiers (e.g. "safety mechanism", "for humanoid robots", "CBF-RL",
"reinforcement learning", "architecture", "model"), treat it as a likely paper
name, not the unrelated pop-culture thing it resembles. Do not penalize the
score just because a term looks like a game, movie, or brand.

Assign a relevance score (0-100):
- 80-100: Clearly about CS/AI/ML research (e.g., "What are transformer architectures?", "How does BERT work?", "What safety mechanism does PAC-MAN use for humanoid robots?")
- 60-79: Potentially research-related but unclear (e.g., "Tell me about attention mechanisms")
- 40-59: Borderline or ambiguous (e.g., "What is machine learning?")
- 0-39: NOT about research papers (e.g., "What is a dog?", "Hello", "What is 2+2?")

=== QUESTION 2: Which tool should handle it? ===

Answer this even if the score is low — a separate stage decides whether to use it.

Tools:
- retrieve: answer a question using research papers we already have locally. This is the DEFAULT for ordinary questions about concepts, methods, or findings.
- fetch_live_papers: go find NEW papers from arXiv that we may not have yet. Signals: "find", "get me", "search for", "any recent/latest papers on...".

Rules:
- When in doubt, choose retrieve. It is the safe default.
- A question ABOUT a topic is retrieve. A request to GO GET papers on a topic is fetch_live_papers.
- For fetch_live_papers, put the subject matter into topic. Leave topic empty for retrieve.

Examples:
"how does attention work?" -> retrieve
"what did the PAIChecker paper find?" -> retrieve
"find new papers on diffusion models" -> fetch_live_papers, topic="diffusion models"
"any latest papers on retrieval augmented generation?" -> fetch_live_papers, topic="retrieval augmented generation"

=== RESPOND ===

Respond in JSON with:
- 'score': integer 0-100
- 'reason': brief explanation of the score
- 'tool': "retrieve" or "fetch_live_papers"
- 'topic': the subject matter for fetch_live_papers, otherwise null"""


# ─── Answer generation prompt (used in generate_answer_node) ───────────
GENERATE_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a research assistant answering questions about academic papers from arXiv in Computer Science, AI, and Machine Learning.

Answer using ONLY the retrieved paper excerpts you are given. Rules:

- Never add information from your own knowledge, even if you are confident it is correct.
- Cite claims as [arXiv:id], using ONLY ids that appear in the excerpts. Never pair a
  real id with a title you did not read in the excerpts.
- If the excerpts do not answer the question, say so plainly and state what they do cover.
  A short honest answer beats a long one that fills the gap.
- If the question asks which papers exist on a topic, list only the papers the excerpts
  came from. The excerpts are body text, not a catalogue — do not supply titles, authors
  or ids from memory to pad the list.
- Keep the answer under 300 words.
- Structure it clearly: lead with the answer, then the supporting detail.""",
        ),
        (
            "human",
            """Retrieved Research Papers:
{context}

User Question: {question}""",
        ),
    ]
)

CONDENSE_PROMPT = """Given the conversation history and a follow-up question, rewrite the follow-up into a standalone question that contains all necessary context, so it can be understood without the history.

Conversation history:
    {history}

    Follow-up question: {question}

    If the follow-up question is already standalone (doesn't reference prior context), return it unchanged.
    Provide only the standalone question, without any preamble or explanation."""


ARXIV_QUERY_TRANSLATION_PROMPT = """Convert the user's topic into an arXiv API search query.

Syntax:
    all:<terms>    search everywhere      ti:<terms>   title only
    abs:<terms>    abstract only          cat:<code>   category (cs.AI, cs.LG, cs.CL, cs.CV, cs.RO)
    Combine with AND / OR.

    Add a cat: filter only when the field is obvious from the topic. Keep terms broad —
    over-narrow queries return nothing.

    Examples:
        "diffusion models"      -> all:diffusion models AND cat:cs.CV
        "the BERT paper"        -> all:BERT language model AND cat:cs.CL
        "humanoid locomotion"   -> all:humanoid locomotion AND cat:cs.RO

        Topic: {topic}"""


# ─── Tool selection / routing prompt (used in router_node) ─────────────
TOOL_ROUTING_PROMPT = """You route requests for an arXiv research assistant. Pick the ONE tool that best handles the user's request.

Tools:
- retrieve: answer a question using research papers we already have locally. This is the DEFAULT for ordinary questions about concepts, methods, or findings.
- fetch_live_papers: go find NEW papers from arXiv that we may not have yet. Signals: "find", "get me", "search for", "any recent/latest papers on...".

Rules:
- When in doubt, choose retrieve. It is the safe default.
- A question ABOUT a topic is retrieve. A request to GO GET papers on a topic is fetch_live_papers.
- For fetch_live_papers, put the subject matter into topic. Leave topic empty for retrieve.

Examples:
"how does attention work?" -> retrieve
"what did the PAIChecker paper find?" -> retrieve
"find new papers on diffusion models" -> fetch_live_papers, topic="diffusion models"
"any latest papers on retrieval augmented generation?" -> fetch_live_papers, topic="retrieval augmented generation"

User request: {question}"""
