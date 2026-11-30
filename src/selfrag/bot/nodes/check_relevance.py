import logging
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from selfrag.bot.llm import DailyQuotaExceeded, get_llm, invoke_with_retry
from selfrag.bot.schemas import BatchRelevanceGrade
from selfrag.bot.state import State
from selfrag.rag.baseline import format_context

logger = logging.getLogger(__name__)

IS_RELEVANT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether a document chunk is relevant to a question.\n\n"
            "A chunk is relevant if it contains information that helps answer the question, "
            "even if it holds only part of the answer. It does NOT need to answer the question fully.\n"
            "A chunk also counts as relevant if it states something that IMPLIES part of the answer, "
            "even without naming the entity in the question.\n"
            "If the question asks for several things, a chunk is relevant when it helps with ANY of them.\n"
            "A chunk that is merely about the same general topic, but has nothing that helps "
            "answer this specific question, is NOT relevant.\n\n"
            "You get several numbered chunks; return one verdict per chunk, using the chunk numbers.\n\n"
            "Examples:\n"
            "- Question: 'Which plan includes NexaSupport?' / chunk listing a plan's included products "
            "-> relevant.\n"
            "- Question: 'Which plan includes NexaSupport?' / chunk saying a plan includes 'all products' "
            "-> relevant (all products implies NexaSupport).\n"
            "- Question: 'What is the Growth plan price?' / chunk with the Starter plan price only "
            "-> not relevant.\n"
            "- Question: 'Does NexaChat integrate with Telegram?' / chunk about billing discounts "
            "-> not relevant.\n\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nChunks:\n{documents}")
    ]
)


def _grade_chunks(question: str, docs: list[Document]) -> list[bool]:
    """ISREL for all chunks in ONE call. Keeps every chunk if grading fails or a verdict is missing."""
    numbered = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    try:
        chain = IS_RELEVANT_PROMPT | get_llm().with_structured_output(BatchRelevanceGrade)
        result: BatchRelevanceGrade = invoke_with_retry(chain, {"question": question, "documents": numbered})
        by_index = {v.index: v.is_relevant for v in result.verdicts}
        return [by_index.get(i, True) for i in range(1, len(docs) + 1)]
    except DailyQuotaExceeded:
        raise
    except Exception:
        logger.exception("relevance grading failed, keeping all chunks")
        return [True] * len(docs)


def check_relevance(state: State) -> dict:
    """Keep only the chunks that pass ISREL. Graded against the original question, not the rewritten query."""
    question, docs = state["question"], state["docs"]
    if not docs:
        return {"relevant_docs": [], "context": "", "steps": ["check_relevance"]}

    verdicts = _grade_chunks(question, docs)

    relevant = [d for d, keep in zip(docs, verdicts) if keep]
    return {
        "relevant_docs": relevant,
        "context": format_context(relevant),
        "steps": ["check_relevance"],
    }
