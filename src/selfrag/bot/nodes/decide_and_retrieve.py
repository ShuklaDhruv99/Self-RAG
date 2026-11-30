from selfrag.bot.nodes.decide_retrieval import decide_retrieval
from selfrag.bot.nodes.parallel import run_parallel
from selfrag.bot.nodes.retrieve import retrieve
from selfrag.bot.state import State


def decide_and_retrieve(state: State) -> dict:
    """Decide whether retrieval is needed while already retrieving. The retrieved docs are simply
    ignored for greetings; this saves one sequential model call on every document question."""
    return run_parallel(state, decide_retrieval, retrieve)
