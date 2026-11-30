import logging

from langchain_core.prompts import ChatPromptTemplate

from selfrag.bot.llm import DailyQuotaExceeded, get_llm, invoke_with_retry
from selfrag.bot.nodes.check_support import IS_SUP_PROMPT
from selfrag.bot.nodes.check_usefulness import IS_USE_PROMPT
from selfrag.bot.schemas import AnswerGrade
from selfrag.bot.state import State

logger = logging.getLogger(__name__)

# One call does both checks, so the two original rubrics are reused verbatim.
ANSWER_GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Do TWO independent checks on the ANSWER and return both verdicts.\n\n"
            "CHECK 1 (is_sup):\n" + IS_SUP_PROMPT.messages[0].prompt.template.replace("{", "{{").replace("}", "}}") +
            "\n\nCHECK 2 (is_use):\n" + IS_USE_PROMPT.messages[0].prompt.template.replace("{", "{{").replace("}", "}}") +
            "\n\nThe two checks do not influence each other."
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}\n\nContext:\n{context}\n"),
    ]
)


def check_answer(state: State) -> dict:
    """ISSUP and ISUSE in a single model call. The router then reads both labels."""
    try:
        chain = ANSWER_GRADE_PROMPT | get_llm().with_structured_output(AnswerGrade)
        grade: AnswerGrade = invoke_with_retry(
            chain, {"question": state["question"], "answer": state["answer"], "context": state["context"]}
        )
        issup, isuse = grade.is_sup, grade.is_use
    except DailyQuotaExceeded:
        raise
    except Exception:
        logger.exception("check_answer failed, defaulting to no_support / not_useful")
        issup, isuse = "no_support", "not_useful"

    update = {"issup": issup, "isuse": isuse, "steps": ["check_support", "check_usefulness"]}
    if isuse == "useful":
        update["final_answer"] = state["answer"]
    return update
