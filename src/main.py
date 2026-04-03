"""
Main typer app for ConvFinQA
"""

import asyncio

import typer
from rich import print as rich_print

from src.chat.session import FinancialChatSession
from src.data.loader import load_record
from src.eval_funcs.evaluation import test_all_train_records

app = typer.Typer(
    name="main",
    help="Boilerplate app for ConvFinQA",
    add_completion=True,
    no_args_is_help=True,
)


@app.command()
def chat(record_id: str) -> None:
    """Start an interactive chat session for a given record ID.
    Usage: python main.py chat --record-id <record_id>"""
    record = load_record(record_id)
    session = FinancialChatSession(record)

    async def loop() -> None:
        while True:
            question = input(">> ")
            if question.strip().lower() in {"exit", "quit"}:
                break

            ans = await session.ask(question)
            rich_print(f"[blue][bold]assistant:[/bold] {ans}[/blue]")

    asyncio.run(loop())


@app.command()
def eval_train_set() -> None:
    """
    Evaluate all training records using configured data_path.
    """
    asyncio.run(test_all_train_records())


if __name__ == "__main__":
    app()
