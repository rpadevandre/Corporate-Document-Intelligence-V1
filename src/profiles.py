from dataclasses import dataclass


@dataclass
class RuntimeProfile:
    name: str
    use_llm: bool
    llm_provider: str
    llm_model: str
    llm_base_model: str
    llm_adapter_dir: str
    top_k: int


PROFILES = {
    "local_safe": RuntimeProfile(
        name="local_safe",
        use_llm=True,
        llm_provider="ollama",
        llm_model="llama3.1:8b-instruct-q4_K_M",
        llm_base_model="",
        llm_adapter_dir="",
        top_k=5,
    ),
    "quality_api": RuntimeProfile(
        name="quality_api",
        use_llm=True,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_base_model="",
        llm_adapter_dir="",
        top_k=6,
    ),
    "adapter_fast": RuntimeProfile(
        name="adapter_fast",
        use_llm=True,
        llm_provider="adapter",
        llm_model="",
        llm_base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        llm_adapter_dir="out/finetune_tinyllama/adapter",
        top_k=5,
    ),
}


def resolve_profile(name: str | None) -> RuntimeProfile | None:
    if not name:
        return None
    return PROFILES.get(name)
