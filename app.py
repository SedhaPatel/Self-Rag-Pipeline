"""
Self-RAG Agent — Streamlit App
--------------------------------
This app wraps the Self-RAG LangGraph pipeline (originally built in
self_rag_7.ipynb) in a Streamlit UI.

IMPORTANT: The core RAG/agent logic below (state schema, prompts, node
functions, routing functions, graph wiring, and all parameters such as
chunk_size, chunk_overlap, k, model name, temperature, MAX_RETRIES,
MAX_REWRITE_TRIES, max_results, recursion_limit) are kept EXACTLY as in
the original notebook. The only functional change is *where the inputs
come from*:
  - Groq / Tavily API keys are entered by the user in the sidebar
    (instead of being loaded from a local .env file).
  - Source PDFs are uploaded by the user in the sidebar (instead of
    being loaded from a fixed ./documents/ folder).
"""

import os
import tempfile
from typing import List, TypedDict, Literal

import streamlit as st
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, START, END


# =========================================================
# State schema (unchanged from notebook, Cell 6)
# =========================================================
class State(TypedDict):
    question: str

    retrieval_query: str
    rewrite_tries: int

    need_retrieval: Literal[True, False]
    docs: List[Document]
    relevant_docs: List[Document]
    answer: str
    relevant_context: str
    web_query: str
    source: Literal["web", "local_docs", "parametric"]

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

    retries: int
    web_retries: int

    isuse: Literal["useful", "not_useful"]
    use_reason: str


# =========================================================
# Helper: load user-uploaded PDFs (replaces hardcoded paths
# from Cell 5 — this is the only place doc *source* changes)
# =========================================================
def load_uploaded_pdfs(uploaded_files) -> List[Document]:
    docs: List[Document] = []
    tmp_dir = tempfile.mkdtemp()
    for uf in uploaded_files:
        file_path = os.path.join(tmp_dir, uf.name)
        with open(file_path, "wb") as f:
            f.write(uf.getbuffer())
        docs += PyPDFLoader(file_path).load()
    return docs


# =========================================================
# Builder: constructs the exact Self-RAG graph from the
# notebook (Cells 7-23), closing over the user-configured
# retriever / llm / tavily instances. No parameters changed.
# =========================================================
def build_self_rag_app(docs: List[Document], llm: ChatGroq, tavily: TavilySearch):

    # ---- Cell 7: chunking ----
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150
    ).split_documents(docs)

    # ---- Cell 8: embeddings + vector store ----
    hf_token = os.getenv("HF_TOKEN")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "token": hf_token
        })
    vector_store = FAISS.from_documents(chunks, embedding_model)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # ---- Cell 10: retrieval decision ----
    class Retrieval_Decision(BaseModel):
        should_retrieve: Literal[True, False] = Field(
            ...,
            description="True if external documents are needed to answer reliably, else False."
        )

    retrieval_decision_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You decide whether retrieval is needed.\n"
                "Return JSON that matches this schema:\n"
                "{{'should_retrieve': boolean}}\n\n"
                "Guidelines:\n"
                "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
                "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
                "- If unsure, choose True."
            ),
            ("human", "Question: {question}"),
        ]
    )

    should_retrieve_llm = llm.with_structured_output(Retrieval_Decision)

    def decide_retrieval(state: State):
        decision: Retrieval_Decision = should_retrieve_llm.invoke(
            retrieval_decision_prompt.format_messages(question=state["question"])
        )
        return {"need_retrieval": decision.should_retrieve}

    # ---- Cell 11: direct generation ----
    direct_generation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only your general knowledge.\n"
                "Do NOT assume access to external documents.\n"
                "If you are unsure or the answer requires specific sources, say:\n"
                "'I don't know based on my general knowledge.'"
            ),
            ("human", "{question}"),
        ]
    )

    def direct_generate(state: State):
        output = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
        return {"answer": output.content, "source": "parametric"}

    # ---- Cell 12: retrieve docs ----
    def retrieve_docs(state: State):
        retrieved_docs = retriever.invoke(state.get("retrieval_query") or state["question"])
        return {"docs": retrieved_docs, "source": "local_docs"}

    # ---- Cell 13: relevance check ----
    class relevance_check(BaseModel):
        is_relevant: Literal[True, False] = Field(..., description="True if the document is relevant to answer the question, else False.")

    is_relevant_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are judging document relevance.\n"
                "Return JSON that matches this schema:\n"
                "{{'is_relevant': boolean}}\n\n"
                "A document is relevant if it contains information useful for answering the question."
            ),
            (
                "human",
                "Question:\n{question}\n\nDocument:\n{document}"
            ),
        ]
    )

    relevance_llm = llm.with_structured_output(relevance_check)

    def find_relevant_docs(state: State):
        relevant_docs: List[Document] = []

        for doc in state["docs"]:
            decision: relevance_check = relevance_llm.invoke(
                is_relevant_prompt.format_messages(
                    question=state["question"],
                    document=doc.page_content
                )
            )
            if decision.is_relevant == True:
                relevant_docs.append(doc)

        return {"relevant_docs": relevant_docs}

    # ---- Cell 14: generate from context ----
    rag_generation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a business RAG assistant.\n"
                "Answer the user's question using ONLY the provided context.\n"
                "If the context does not contain enough information, say:\n"
                "'No relevant document found.'\n"
                "Do not use outside knowledge.\n"
            ),
            (
                "human",
                "Question:\n{question}\n\n"
                "Context:\n{relevant_context}\n"
            ),
        ]
    )

    def generate_from_context(state: State):
        relevant_context = "\n\n---\n\n".join(
            [d.page_content for d in state.get("relevant_docs", [])]
        ).strip()

        if not relevant_context:
            return {"answer": "No relevant document found.", "relevant_context": ""}

        out = llm.invoke(
            rag_generation_prompt.format_messages(
                question=state["question"],
                relevant_context=relevant_context
            )
        )
        return {
            "answer": out.content,
            "relevant_context": relevant_context,
            "source": state.get("source", "local_docs"),
        }

    # ---- Cell 15: query rewrite (web) + web search ----
    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user question into a web search query composed of keywords.\n"
                "Rules:\n"
                "- Keep it short (6–14 words).\n"
                "- If the question implies recency, add (last 30 days).\n"
                "- Do NOT answer the question.\n"
                "- Return only the query text, without JSON, quotes, or explanations.\n"
            ),
            ("human", "Question: {question}"),
        ]
    )

    rewrite_chain = rewrite_prompt | llm

    def rewrite_query_node(state: State):
        out = rewrite_chain.invoke({"question": state["question"]})
        return {"web_query": out.content.strip()}

    def web_search_node(state: State):
        q = state.get("web_query") or state["question"]
        response = tavily.invoke({"query": q})
        results = response.get("results", []) if isinstance(response, dict) else response

        docs_out = []
        for r in results or []:
            if isinstance(r, str):
                text = r
                title = ""
                url = ""
            else:
                title = r.get("title", "")
                url = r.get("url", "")
                content = r.get("content", "") or r.get("snippet", "")
                text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            docs_out.append(
                Document(
                    page_content=text,
                    metadata={"source": "web", "url": url, "title": title},
                )
            )

        return {
            "docs": docs_out,
            "relevant_docs": [],  # Explicitly reset to prevent stale local docs from persisting
            "source": "web",
            "web_retries": state.get("web_retries", 0) + 1,
        }

    # ---- Cell 16: routing after decide ----
    def route_after_decide(state: State) -> Literal["direct_generate", "retrieve_docs"]:
        if state["need_retrieval"] == True:
            return "retrieve_docs"
        return "direct_generate"

    # ---- Cell 17: routing after relevance ----
    MAX_RETRIES = 10

    def route_after_relevance(state: State) -> Literal["generate_from_context", "rewrite_query_node", "web_search_exhausted"]:
        if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
            return "generate_from_context"

        if state.get("web_retries", 0) >= MAX_RETRIES:
            return "web_search_exhausted"

        return "rewrite_query_node"

    def web_search_exhausted(state: State):
        return {
            "answer": "No relevant documents found after the web search retry limit was reached.",
            "source": "web",
        }

    # ---- Cell 18: IsSUP verify + revise loop ----
    class IsSUPDecision(BaseModel):
        issup: Literal["fully_supported", "partially_supported", "no_support"]
        evidence: List[str] = Field(default_factory=list)

    issup_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
                "Return JSON with keys: issup, evidence.\n"
                "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
                "How to decide issup:\n"
                "- fully_supported:\n"
                "  Claims directly supported by context\n"
                "  OR mathematically/logically derived from supported facts.\n\n"
                "- partially_supported:\n"
                "  Main answer supported, but some extra claims are unsupported.\n\n"
                "- no_support:\n"
                "  Answer cannot be derived from the context.\n\n"
                "Rules:\n"
                "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
                "- Do not use outside knowledge."
            ),
            (
                "human",
                "Question:\n{question}\n\n"
                "Answer:\n{answer}\n\n"
                "Context:\n{relevant_context}\n"
            ),
        ]
    )

    issup_llm = llm.with_structured_output(IsSUPDecision)

    def is_sup(state: State):
        decision: IsSUPDecision = issup_llm.invoke(
            issup_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                relevant_context=state.get("relevant_context", ""),
            )
        )
        return {"issup": decision.issup, "evidence": decision.evidence}

    def route_after_issup(state: State) -> Literal["accept_answer", "revise_answer"]:
        if state.get("issup") == "fully_supported":
            return "accept_answer"

        if state.get("retries", 0) >= MAX_RETRIES:
            return "accept_answer"

        return "revise_answer"

    # ---- Cell 19: accept answer ----
    def accept_answer(state: State):
        return {}  # keep answer as-is

    # ---- Cell 20: revise answer ----
    revise_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a strict RAG answer reviser.\n"
            "Use ONLY the provided context.\n"
            "You may perform calculations or logical reasoning directly derived from the context.\n"
            "Do not introduce external facts.\n"
            "Preserve all supported facts.\n"
            "Remove unsupported claims.\n"
            "Answer the user's question directly."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "Context:\n{relevant_context}"
        )
    ])

    def revise_answer(state: State):
        out = llm.invoke(
            revise_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                relevant_context=state.get("relevant_context", ""),
            )
        )
        return {
            "answer": out.content,
            "retries": state.get("retries", 0) + 1,
        }

    # ---- Cell 21: IsUSE check ----
    class IsUSEDecision(BaseModel):
        isuse: Literal["useful", "not_useful"]
        reason: str = Field(..., description="Short reason in 1 line.")

    isuse_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
                "Goal:\n"
                "- Decide if the answer actually addresses what the user asked.\n\n"
                "Return JSON with keys: isuse, reason.\n"
                "isuse must be one of: useful, not_useful.\n\n"
                "Rules:\n"
                "- useful: The answer directly answers the question or provides the requested specific info.\n"
                "- not_useful: The answer is generic, off-topic, or only gives related background without answering.\n"
                "- Do NOT use outside knowledge.\n"
                "- Do NOT re-check grounding (IsSUP already did that). Only check: 'Did we answer the question?'\n"
                "- Keep reason to 1 short line."
            ),
            (
                "human",
                "Question:\n{question}\n\nAnswer:\n{answer}"
            ),
        ]
    )

    isuse_llm = llm.with_structured_output(IsUSEDecision)

    def is_use(state: State):
        decision: IsUSEDecision = isuse_llm.invoke(
            isuse_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
            )
        )
        return {"isuse": decision.isuse, "use_reason": decision.reason}

    MAX_REWRITE_TRIES = 3

    def route_after_isuse(state: State) -> Literal["END", "no_answer_found", "rewrite_question"]:
        if state.get("isuse") == "useful":
            return "END"
        if state.get("rewrite_tries", 0) >= MAX_REWRITE_TRIES:
            return "no_answer_found"
        return "rewrite_question"

    def no_answer_found(state: State):
        return {"answer": "No answer found.", "relevant_context": ""}

    # ---- Cell 22: rewrite question (retrieval query) ----
    class RewriteDecision(BaseModel):
        retrieval_query: str = Field(
            ...,
            description="Rewritten query optimized for vector retrieval against internal company PDFs."
        )

    rewrite_for_retrieval_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user's QUESTION into a query optimized for vector retrieval over INTERNAL company PDFs.\n\n"
                "Rules:\n"
                "- Keep it short (6–16 words).\n"
                "- Preserve key entities (e.g., NexaAI, plan names).\n"
                "- Add 2–5 high-signal keywords that likely appear in policy/pricing docs.\n"
                "- Remove filler words.\n"
                "- Do NOT answer the question.\n"
                "- Output JSON with key: retrieval_query\n\n"
                "Examples:\n"
                "Q: 'Do NexaAI plans include a free trial?'\n"
                "-> {{'retrieval_query': 'NexaAI free trial duration trial period plans'}}\n\n"
                "Q: 'What is NexaAI refund policy?'\n"
                "-> {{'retrieval_query': 'NexaAI refund policy cancellation refund timeline charges'}}"
            ),
            (
                "human",
                "QUESTION:\n{question}\n\n"
                "Previous retrieval query:\n{retrieval_query}\n\n"
                "Answer (if any):\n{answer}"
            ),
        ]
    )

    rewrite_llm = llm.with_structured_output(RewriteDecision)

    def rewrite_question(state: State):
        decision: RewriteDecision = rewrite_llm.invoke(
            rewrite_for_retrieval_prompt.format_messages(
                question=state["question"],
                retrieval_query=state.get("retrieval_query", ""),
                answer=state.get("answer", ""),
            )
        )

        return {
            "retrieval_query": decision.retrieval_query,
            "rewrite_tries": state.get("rewrite_tries", 0) + 1,
            "docs": [],
            "relevant_docs": [],
            "relevant_context": "",
        }

    # ---- Cell 23: build the graph ----
    graph = StateGraph(State)

    graph.add_node("Decide_retrieval", decide_retrieval)
    graph.add_node("direct_generate", direct_generate)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("find_relevant_docs", find_relevant_docs)
    graph.add_node("generate_from_context", generate_from_context)
    graph.add_node("rewrite_query_node", rewrite_query_node)
    graph.add_node("web_search_node", web_search_node)
    graph.add_node("web_search_exhausted", web_search_exhausted)
    graph.add_node("Is_it_hallucination", is_sup)

    graph.add_node("accept_answer", accept_answer)
    graph.add_node("revise_answer", revise_answer)

    graph.add_node("Is_it_useful", is_use)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("no_answer_found", no_answer_found)

    graph.add_edge(START, "Decide_retrieval")
    graph.add_conditional_edges("Decide_retrieval",
                                 route_after_decide,
                                 {
                                     "direct_generate": "direct_generate",
                                     "retrieve_docs": "retrieve_docs"
                                 })
    graph.add_edge("direct_generate", END)
    graph.add_edge("retrieve_docs", "find_relevant_docs")
    graph.add_conditional_edges("find_relevant_docs",
                                 route_after_relevance,
                                 {
                                     "generate_from_context": "generate_from_context",
                                     "rewrite_query_node": "rewrite_query_node",
                                     "web_search_exhausted": "web_search_exhausted"
                                 })
    graph.add_edge("generate_from_context", "Is_it_hallucination")
    graph.add_edge("rewrite_query_node", "web_search_node")
    graph.add_edge("web_search_node", "find_relevant_docs")
    graph.add_edge("web_search_exhausted", END)
    graph.add_conditional_edges(
        "Is_it_hallucination",
        route_after_issup,
        {"accept_answer": "accept_answer", "revise_answer": "revise_answer"},
    )
    graph.add_edge("revise_answer", "Is_it_hallucination")
    graph.add_edge("accept_answer", "Is_it_useful")

    graph.add_conditional_edges(
        "Is_it_useful",
        route_after_isuse,
        {
            "END": END,
            "no_answer_found": "no_answer_found",
            "rewrite_question": "rewrite_question"
        },
    )
    graph.add_edge("rewrite_question", "retrieve_docs")
    graph.add_edge("no_answer_found", END)

    compiled_app = graph.compile()
    return compiled_app


# =========================================================
# Streamlit UI
# =========================================================
st.set_page_config(page_title="Self-RAG Agent", page_icon="🧠", layout="wide")

st.title("🧠 Self-RAG Agent")
st.caption(
    "A self-reflective RAG agent: it decides whether retrieval is needed, "
    "checks document relevance, falls back to web search when local docs "
    "don't help, verifies its own answer is grounded (IsSUP), checks the "
    "answer is actually useful (IsUSE), and revises/rewrites as needed."
)

if "app" not in st.session_state:
    st.session_state.app = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("🔑 API Keys")
    groq_api_key = st.text_input("Groq API Key", type="password", help="Used by ChatGroq (model: openai/gpt-oss-120b)")
    tavily_api_key = st.text_input("Tavily API Key", type="password", help="Used for web search fallback")

    st.divider()

    st.header("📄 Knowledge Base Documents")
    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    st.divider()

    build_clicked = st.button("🚀 Build Knowledge Base", use_container_width=True)
    reset_clicked = st.button("♻️ Reset", use_container_width=True)

    if reset_clicked:
        st.session_state.app = None
        st.session_state.chat_history = []
        st.rerun()

    if build_clicked:
        if not groq_api_key:
            st.error("Please enter your Groq API key.")
        elif not tavily_api_key:
            st.error("Please enter your Tavily API key.")
        elif not uploaded_files:
            st.error("Please upload at least one PDF document.")
        else:
            with st.spinner("Reading documents, building embeddings, and compiling the agent graph..."):
                # Make keys available exactly the way the original code expects
                # them (ChatGroq / TavilySearch read these env vars by default,
                # the same way load_dotenv() populated them in the notebook).
                os.environ["GROQ_API_KEY"] = groq_api_key
                os.environ["TAVILY_API_KEY"] = tavily_api_key

                try:
                    docs = load_uploaded_pdfs(uploaded_files)

                    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
                    tavily = TavilySearch(max_results=5)

                    st.session_state.app = build_self_rag_app(docs, llm, tavily)
                    st.session_state.chat_history = []
                    st.success(f"Knowledge base ready — indexed {len(docs)} page(s) from {len(uploaded_files)} PDF(s).")
                except Exception as e:
                    st.session_state.app = None
                    st.error(f"Failed to build the knowledge base: {e}")

    if st.session_state.app is not None:
        st.success("✅ Agent is ready")
    else:
        st.info("Enter your API keys, upload PDFs, then click **Build Knowledge Base**.")

# ---------------- Main area: ask questions ----------------
st.subheader("Ask a question")

question = st.text_input(
    "Your question",
    placeholder="e.g. What is NexaAI's refund policy?",
    disabled=st.session_state.app is None,
)
ask_clicked = st.button("Ask", type="primary", disabled=st.session_state.app is None)

if ask_clicked and question.strip():
    initial_state = {
        "question": question,
        "need_retrieval": False,

        "retrieval_query": "",
        "rewrite_tries": 0,

        "docs": [],
        "relevant_docs": [],
        "answer": "",
        "relevant_context": "",
        "web_query": "",
        "issup": "",
        "source": "parametric",
        "retries": 0,
        "web_retries": 0,
        "isuse": "",
        "use_reason": "",
    }

    with st.spinner("Running the Self-RAG agent..."):
        try:
            result = st.session_state.app.invoke(
                initial_state,
                config={"recursion_limit": 80},  # allow revise <-> verify loops
            )
            st.session_state.chat_history.append({"question": question, "result": result})
        except Exception as e:
            st.error(f"Something went wrong while running the agent: {e}")

# ---------------- Display results ----------------
for entry in reversed(st.session_state.chat_history):
    q = entry["question"]
    result = entry["result"]

    st.markdown("---")
    st.markdown(f"**Q: {q}**")
    st.markdown(result.get("answer", ""))

    with st.expander("🔍 Execution details"):
        st.write("**Need Retrieval:**", result.get("need_retrieval"))
        st.write("**Source:**", result.get("source"))

        st.write("**Total retrieved docs:**", len(result.get("docs", [])))
        st.write("**Relevant docs:**", len(result.get("relevant_docs", [])))

        st.write("**Rewrite tries (retrieval):**", result.get("rewrite_tries", 0))
        st.write("**Support revise tries:**", result.get("retries", 0))
        st.write("**Web search retries used:**", result.get("web_retries", 0))

        st.write("**IsSUP (grounding):**", result.get("issup"))
        evidence = result.get("evidence", [])
        if evidence:
            st.write("**Evidence:**")
            for e in evidence:
                st.write("-", e)

        st.write("**IsUSE (usefulness):**", result.get("isuse"))
        st.write("**Usefulness reason:**", result.get("use_reason"))

        if result.get("relevant_docs"):
            st.write("**Relevant document chunks:**")
            for i, doc in enumerate(result["relevant_docs"], 1):
                st.text_area(f"Relevant chunk {i}", doc.page_content, height=120, key=f"{q}-relevant-{i}")

        if result.get("docs"):
            st.write("**All retrieved document chunks:**")
            for i, doc in enumerate(result["docs"], 1):
                st.text_area(f"Retrieved chunk {i}", doc.page_content, height=120, key=f"{q}-doc-{i}")
