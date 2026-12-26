from langgraph.checkpoint.memory import MemorySaver


def get_checkpointer():
    """Keeps the paused run in memory while the human reviews the papers. It is lost when the program stops."""
    return MemorySaver()
