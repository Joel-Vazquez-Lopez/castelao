import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="session")
def tiny():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype=torch.float32)
    model.eval()
    return model, tok
