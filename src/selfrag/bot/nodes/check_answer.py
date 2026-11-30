from selfrag.bot.nodes.check_support import check_support
from selfrag.bot.nodes.check_usefulness import check_usefulness
from selfrag.bot.nodes.parallel import run_parallel
from selfrag.bot.state import State


def check_answer(state: State) -> dict:
    """Run the support (ISSUP) and usefulness (ISUSE) checks at the same time. The router then reads both labels."""
    return run_parallel(state, check_support, check_usefulness)
