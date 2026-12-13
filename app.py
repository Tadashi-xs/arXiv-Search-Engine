import os
import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt

from pyfiglet import Figlet
from rich.align import Align

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

console = Console()

METHODS = {
    "bm25": "BM25",
    "dense": "Bi-encoder + Exact Search",
    "ivf": "Bi-encoder + IVF",
    "hybrid": "BM25 + Dense + RRF",
    "reranked": "BM25 + Dense + RRF + Cross-encoder",
    "final": "BM25 + IVF + RRF + Cross-encoder"
}


def configure_environment(online=False):
    os.environ["HF_HUB_OFFLINE"] = "0" if online else "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"


def print_header(engine, args):
    console.print()
    console.print(Panel(
        Align.center(Text(Figlet(font="slant", width=200).renderText("arXiv Search Engine"), style="bold cyan")),
        border_style="cyan",
        padding=(1, 2)
    ))

    table = Table.grid(padding=(0, 3))
    table.add_column(style="dim")
    table.add_column(style="bold")
    table.add_row("Corpus", f"{len(engine.corpus):,} documents")
    table.add_row("Method", METHODS[args.method])
    table.add_row("Top-K", str(args.top_k))

    if args.method in ["reranked", "final"]:
        table.add_row("Reranking depth", str(args.depth))

    if args.method in ["ivf", "final"]:
        table.add_row("IVF nprobe", str(args.nprobe))

    console.print(table)
    console.print()


def print_results(engine, query, args):
    with console.status("[cyan]Searching...[/cyan]", spinner="dots"):
        start = time.perf_counter()
        results = engine.search_results(query, method=args.method, k=args.top_k, depth=args.depth)
        elapsed = (time.perf_counter() - start) * 1000

    console.print()
    console.rule(Text(query, style="bold white"), style="cyan")
    console.print(
        f"[green]{len(results)} results[/green]"
        f"  [dim]|[/dim]  [yellow]{elapsed:.2f} ms[/yellow]"
    )

    if results.empty:
        console.print("[yellow]No results found[/yellow]")
        return

    for row in results.itertuples(index=False):
        console.print()
        title = Text()
        title.append(f"{row.rank:02d}. ", style="bold cyan")
        title.append(str(row.title), style="bold white")
        console.print(title)

        url = Text(str(row.url), style="cyan underline")
        url.stylize(f"link {row.url}")
        console.print(url)

        if args.abstract:
            console.print(Text(str(row.abstract), style="dim"))

    console.print()
    console.rule(style="dim")


def main():
    parser = argparse.ArgumentParser(description="arXiv Search Engine")
    parser.add_argument("--query", type=str)
    parser.add_argument("--method", choices=METHODS, default="final")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--abstract", action="store_true")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.depth < 1:
        parser.error("--depth must be positive")
    if args.nprobe < 1:
        parser.error("--nprobe must be positive")

    configure_environment(args.online)
    start = time.perf_counter()

    with console.status("[cyan]Initializing search engine...[/cyan]", spinner="dots"):
        from src.search import SearchEngine

        if args.method != "bm25":
            from transformers.utils import logging as transformers_logging
            from huggingface_hub.utils import logging as hub_logging

            transformers_logging.set_verbosity_error()
            transformers_logging.disable_progress_bar()
            hub_logging.set_verbosity_error()

        engine = SearchEngine(DATA_DIR, nprobe=args.nprobe)

        try:
            engine.prepare(args.method)
        except ValueError as error:
            parser.error(str(error))
        except OSError as error:
            if args.method != "bm25" and not args.online:
                console.print("[yellow]If model files are missing, retry with --online.[/yellow]")
            raise error

    elapsed = time.perf_counter() - start
    print_header(engine, args)
    console.print(
        f"[bold green]Search engine is ready[/bold green] "
        f"[dim]({elapsed:.2f} s)[/dim]"
    )
    console.print()

    if args.query is not None:
        print_results(engine, args.query, args)
        return

    console.print("[dim]Type 'exit' to quit[/dim]")
    console.print()

    while True:
        try:
            query = Prompt.ask("[bold cyan]Search[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if query.lower() == "exit":
            break
        if query:
            print_results(engine, query, args)

    console.print("\n[dim]Session closed[/dim]")


if __name__ == "__main__":
    main()
