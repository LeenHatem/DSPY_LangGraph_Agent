#!/usr/bin/env python3
"""Main CLI entrypoint for the Retail Analytics Copilot."""

import json
import click
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.progress import track
import dspy

console = Console()


def setup_dspy():
    """Configure DSPy with Ollama."""
    try:
        lm = dspy.LM(
            model="ollama_chat/phi3.5:3.8b-mini-instruct-q4_K_M",
            api_base="http://localhost:11434",
            api_key=""
        )
        dspy.configure(lm=lm)
        console.print("[green]✓ DSPy configured with Ollama[/green]")
        return lm
    except Exception as e:
        console.print(f"[yellow]⚠ DSPy/Ollama setup warning: {e}[/yellow]")
        console.print("[yellow]  Falling back to rule-based processing[/yellow]")
        return None


@click.command()
@click.option('--batch', type=click.Path(exists=True), required=True,
              help='Path to JSONL file with questions')
@click.option('--out', type=click.Path(), required=True,
              help='Path to output JSONL file')
@click.option('--db', type=click.Path(), default='data/northwind.sqlite',
              help='Path to SQLite database')
@click.option('--docs', type=click.Path(), default='docs',
              help='Path to docs directory')
@click.option('--trace', is_flag=True, help='Enable detailed tracing')
def main(batch: str, out: str, db: str, docs: str, trace: bool):
    """Run the Retail Analytics Copilot on a batch of questions."""
    
    console.print("\n[bold blue]═══════════════════════════════════════════════════════════[/bold blue]")
    console.print("[bold blue]        Retail Analytics Copilot - Hybrid Agent            [/bold blue]")
    console.print("[bold blue]═══════════════════════════════════════════════════════════[/bold blue]\n")
    
    # Setup DSPy
    lm = setup_dspy()
    
    # Verify paths
    if not Path(db).exists():
        console.print(f"[red]✗ Database not found: {db}[/red]")
        console.print("[yellow]  Run: curl -L -o data/northwind.sqlite https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db[/yellow]")
        return
    
    if not Path(docs).exists():
        console.print(f"[red]✗ Docs directory not found: {docs}[/red]")
        return
    
    console.print(f"[green]✓ Database: {db}[/green]")
    console.print(f"[green]✓ Docs: {docs}[/green]")
    
    # Initialize agent
    from agent.graph_hybrid import RetailAnalyticsCopilot
    
    try:
        agent = RetailAnalyticsCopilot(db_path=db, docs_dir=docs, lm=lm)
        console.print("[green]✓ Agent initialized[/green]\n")
    except Exception as e:
        console.print(f"[red]✗ Failed to initialize agent: {e}[/red]")
        return
    
    # Load questions
    questions = []
    with open(batch, 'r') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    console.print(f"[cyan]Processing {len(questions)} questions...[/cyan]\n")
    
    # Process each question
    results = []
    trace_logs = []
    
    for q in track(questions, description="Processing"):
        question_id = q['id']
        question = q['question']
        format_hint = q['format_hint']
        
        console.print(f"\n[bold]Question:[/bold] {question_id}")
        console.print(f"  {question[:80]}..." if len(question) > 80 else f"  {question}")
        
        try:
            output, trace_log = agent.run(question_id, question, format_hint)
            results.append(output)
            
            if trace:
                trace_logs.append({
                    "question_id": question_id,
                    "trace": trace_log
                })
            
            console.print(f"  [green]→ Answer: {json.dumps(output['final_answer'])[:60]}...[/green]")
            console.print(f"  [dim]Confidence: {output['confidence']:.2f}, Citations: {len(output['citations'])}[/dim]")
            
        except Exception as e:
            console.print(f"  [red]✗ Error: {e}[/red]")
            # Do NOT include a 'null_answer' field in the output JSON.
            results.append({
                "id": question_id,
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)}",
                "citations": []
            })
    
    # Write results
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    console.print(f"\n[green]✓ Results written to {out}[/green]")
    
    # Write trace if enabled
    if trace and trace_logs:
        trace_path = out.replace('.jsonl', '_trace.json')
        with open(trace_path, 'w') as f:
            json.dump(trace_logs, f, indent=2)
        console.print(f"[green]✓ Trace written to {trace_path}[/green]")
    
    # Summary table
    console.print("\n[bold]Summary:[/bold]")
    table = Table()
    table.add_column("Question ID", style="cyan")
    table.add_column("Confidence", justify="right")
    table.add_column("Citations", justify="right")
    
    for result in results:
        table.add_row(
            result['id'][:40],
            f"{result['confidence']:.2f}",
            str(len(result['citations']))
        )
    
    console.print(table)

    # The user requested that per-question outputs do not include a
    # `null_answer` flag, so no null-summary is printed here.


if __name__ == '__main__':
    main()