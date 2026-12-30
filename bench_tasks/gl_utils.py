# Reuse galician_bench's own document processing (run `layermap bench`, which makes its import work).
from lm_eval.tasks.galician_bench.utils import process_docs_paraphrases, process_summarization, rouge1, rouge1_agg  # noqa: F401
