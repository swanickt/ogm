import os
from pathlib import Path
from typing import List
from PyPDF2 import PdfMerger
from dotenv import load_dotenv
from pydantic_ai import Agent, BinaryContent

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
gpt_model = os.getenv("GPT_MODEL", "gpt-4o")  # Use a multimodal model

agent = Agent(
    model=gpt_model,
    retries=2,
    model_settings={'temperature': 0.0}
)

def merge_pdfs(pdf_paths: List[str], output_pdf_path: str):
    merger = PdfMerger()
    for pdf in pdf_paths:
        merger.append(pdf)
    merger.write(output_pdf_path)
    merger.close()

def concat_text_files(input_file_paths: List[str]) -> str:
    merged_strs = []
    for path in input_file_paths:
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix != ".pdf":
            try:
                text = p.read_text(encoding='utf-8', errors='ignore')
            except Exception as e:
                print(f"Warning: could not read {p}: {e}")
                continue
            # Choose filekind for code fence
            filekind = {
                ".py": "python",
                ".ttl": "ttl",
                ".csv": "csv",
                ".md": "markdown",
                ".json": "json",
                ".txt": "text"
            }.get(suffix, "text")
            header = f"\n===== {p.name} ({filekind}) =====\n"
            code_block = f"```{filekind}\n{text}\n```"
            merged_strs.append(header + code_block)
    return "\n\n".join(merged_strs)

def main():
    parent_dir = Path(__file__).parent
    input_file_paths = [
        f"{parent_dir}/input_files/Thomas_Swanick_Resume.pdf",
        f"{parent_dir}/input_files/openmathontology.py",
        f"{parent_dir}/input_files/meta.ttl",
        f"{parent_dir}/input_files/student_friendly_molecular_integrals_h5.pdf"
    ]

    # Separate PDF and non-PDF files
    pdf_files = [f for f in input_file_paths if f.lower().endswith('.pdf')]
    non_pdf_files = [f for f in input_file_paths if not f.lower().endswith('.pdf')]

    merged_pdf_path = f"merged_pdf_inputs_{os.getpid()}.pdf"
    if pdf_files:
        merge_pdfs(pdf_files, merged_pdf_path)
        pdf_bytes = Path(merged_pdf_path).read_bytes()
        binary_pdf = BinaryContent(data=pdf_bytes, media_type="application/pdf")
    else:
        binary_pdf = None

    merged_string = concat_text_files(non_pdf_files)

    print(f"=================================== MERGED STRING ===================================\n\n{merged_string}\n\n")

    if binary_pdf and not merged_string:
        result = agent.run_sync(
            [
                "Analyze and summarize the attached pdf, separating your summary by file section and listing a header for each section/file.",
                binary_pdf
            ]
        )
        print(f"=================================== AGENT OUTPUT ===================================\n\n{result.output}\n\n")
    elif binary_pdf and merged_string:
        result = agent.run_sync(
            [
                "Analyze and summarize the attached pdf and following files, separating your summary by file section and listing a header for each section/file.\n\n"
                f"{merged_string}",
                binary_pdf
            ]
        )
        print(f"=================================== AGENT OUTPUT ===================================\n\n{result.output}\n\n")
    else:
        result = agent.run_sync(
            [
                "Analyze and summarize the pdf, separating your summary by file section and listing a header for each section/file.\n\n"
                f"{merged_string}"
            ]
        )
        print(f"=================================== AGENT OUTPUT ===================================\n\n{result.output}\n\n")

if __name__ == '__main__':
    main()
