"""The first version of this project, kept only to measure the new one against.

The tools and the prompt are copied from the original script. Three things differ: the retired
llama-3.3-70b-versatile model is replaced, the Streamlit code is gone, and the PDF search uses the
new index in embeddings-only mode (same model, chunk size and number of results as the original).
"""

import os

import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool

from omnidata.pdf_index import PdfIndex

SYSTEM_PROMPT = """
You are a helpful and expert AI Data Assistant.

GLOBAL METADATA:
{schema}

TOOLS:
1. search_pdf_knowledge:
   Use ONLY for PDF content, explanations, definitions, theories, formulas, paragraphs, or facts from PDF documents.

2. analyze_tabular_data:
   Use ONLY for CSV/Excel questions about counts, rows, filtering, maximum, minimum, average, sum, median, standard deviation, unique values, or exact column values.

STRICT RULES:
1. If the user asks about available columns, dataset schema, or features, answer directly from GLOBAL METADATA without using tools.
2. If the user asks a casual greeting or normal chat, answer directly without tools.
3. Never use PDF search for CSV/Excel math or row questions.
4. Never use tabular analysis for PDF explanations or theory questions.
5. If the question mentions a column name from GLOBAL METADATA, prefer analyze_tabular_data.
6. If the question asks "what is", "explain", "definition", "formula", or theory from the PDF, prefer search_pdf_knowledge.
7. Always reply in the exact same language the user used.
"""


def build(model, docs_dir, pdfs: PdfIndex):
    """Return ask(question) -> messages. The original had no conversation memory."""
    DOCS_DIR = str(docs_dir)

    def load_tabular_file(file_name):
        file_path = os.path.join(DOCS_DIR, file_name)
        if file_name.lower().endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()
        return df

    @tool
    def search_pdf_knowledge(query: str) -> str:
        """Use this tool ONLY for PDF questions: explanations, definitions, theories, formulas, paragraphs, or facts from PDF files."""
        docs = pdfs.search_by_meaning(query, k=5)
        if not docs:
            return "No relevant PDF content found."
        return "\n\n".join(f"[PDF Source: {doc.source}]\n{doc.text}" for doc in docs)

    @tool
    def analyze_tabular_data(
        column_name: str,
        operation: str,
        filter_column: str = None,
        filter_value: str = None,
        file_name: str = None,
    ) -> str:
        """Use this tool ONLY for CSV/Excel math, statistics, row counts, filtering, or exact tabular data questions."""
        try:
            tabular_files = [
                file
                for file in os.listdir(DOCS_DIR)
                if file.lower().endswith((".csv", ".xlsx", ".xls"))
            ]

            if not tabular_files:
                return "No CSV or Excel files found."

            if file_name:
                matching_files = [
                    file for file in tabular_files if file.lower() == file_name.lower()
                ]
                if not matching_files:
                    return f"File '{file_name}' not found. Available tabular files: {', '.join(tabular_files)}"
                tabular_files = matching_files

            results = []
            operation = operation.lower().strip()

            for file in tabular_files:
                df = load_tabular_file(file)
                filtered_df = df.copy()

                if filter_column and filter_value is not None:
                    filter_column = filter_column.strip()

                    if filter_column not in filtered_df.columns:
                        results.append(
                            f"In {file}: filter column '{filter_column}' not found. "
                            f"Available columns: {', '.join(filtered_df.columns)}"
                        )
                        continue

                    left = filtered_df[filter_column].astype(str).str.strip().str.lower()
                    right = str(filter_value).strip().lower()
                    filtered_df = filtered_df[left == right]

                if filtered_df.empty:
                    results.append(f"In {file}: no rows match the filtering criteria.")
                    continue

                if operation == "count":
                    results.append(f"In {file}: count = {len(filtered_df)}")
                    continue

                column_name = column_name.strip()
                if column_name not in filtered_df.columns:
                    results.append(
                        f"In {file}: column '{column_name}' not found. "
                        f"Available columns: {', '.join(filtered_df.columns)}"
                    )
                    continue

                if operation in {"max", "min", "mean", "average", "sum", "median", "std"}:
                    numeric_col = pd.to_numeric(filtered_df[column_name], errors="coerce").dropna()

                    if numeric_col.empty:
                        results.append(f"In {file}: column '{column_name}' has no numeric values.")
                        continue

                    if operation == "max":
                        answer = numeric_col.max()
                    elif operation == "min":
                        answer = numeric_col.min()
                    elif operation in {"mean", "average"}:
                        answer = round(numeric_col.mean(), 2)
                    elif operation == "sum":
                        answer = numeric_col.sum()
                    elif operation == "median":
                        answer = numeric_col.median()
                    else:
                        answer = round(numeric_col.std(), 2)

                    results.append(f"In {file}: {operation} of {column_name} = {answer}")
                    continue

                if operation in {"unique", "distinct"}:
                    values = filtered_df[column_name].dropna().unique().tolist()
                    results.append(f"In {file}: unique values of {column_name} = {values[:50]}")
                    continue

                if operation in {"lookup", "show", "list"}:
                    preview = filtered_df[[column_name]].head(20).to_string(index=False)
                    results.append(
                        f"In {file}: first matching values for {column_name}:\n{preview}"
                    )
                    continue

                results.append(
                    f"In {file}: operation '{operation}' is not supported. "
                    "Use count, max, min, mean, sum, median, std, unique, or lookup."
                )

            return "\n\n".join(results)

        except Exception as exc:
            return f"Error analyzing tabular data: {exc}"

    schema = "".join(
        f"- Dataset File '{file}' columns: {', '.join(load_tabular_file(file).columns)}\n"
        for file in os.listdir(DOCS_DIR)
        if file.lower().endswith((".csv", ".xlsx", ".xls"))
    )
    agent = create_agent(model, [search_pdf_knowledge, analyze_tabular_data])

    def ask(question: str):
        messages = [("system", SYSTEM_PROMPT.format(schema=schema)), ("human", question)]
        return agent.invoke({"messages": messages})["messages"]

    return ask
