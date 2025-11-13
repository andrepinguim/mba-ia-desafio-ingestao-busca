from typing import Any, Dict

from search import RAGPipeline, search_prompt

EXIT_COMMANDS = {"exit", "quit", "sair"}


def main() -> None:
    try:
        pipeline = search_prompt()
    except Exception as exc:
        print(f"Falha ao inicializar a cadeia de busca: {exc}")
        return

    if not isinstance(pipeline, RAGPipeline):
        print("O objeto de busca retornado é inválido.")
        return

    print("Assistente iniciado. Digite sua pergunta ou 'exit' para sair.")

    try:
        while True:
            try:
                question = input("Pergunta> ").strip()
            except EOFError:
                break

            if not question:
                continue

            if question.lower() in EXIT_COMMANDS:
                break

            try:
                result: Dict[str, Any] = pipeline.invoke(question)
            except Exception as exc:  # pragma: no cover - runtime guard
                print(f"Erro ao consultar o modelo: {exc}")
                continue

            answer = result.get("answer", "").strip()
            if answer:
                print(f"\nResposta:\n{answer}\n")

            references = result.get("references") or []
            if references:
                print("Referências:")
                for ref in references:
                    page = ref.get("page", "N/A")
                    source = ref.get("source", "desconhecido")
                    print(f"- {source} (página {page})")
                print()

            usage = result.get("token_usage") or {}
            if usage:
                usage_str = ", ".join(f"{k}: {v}" for k, v in usage.items())
                print(f"Consumo (tokens): {usage_str}\n")
    except KeyboardInterrupt:
        print("\nEncerrando...")

    totals = getattr(pipeline, "usage_totals", lambda: {})()
    if totals:
        usage_summary = ", ".join(f"{k}: {v}" for k, v in totals.items())
        print(f"Total acumulado de tokens: {usage_summary}")


if __name__ == "__main__":
    main()
