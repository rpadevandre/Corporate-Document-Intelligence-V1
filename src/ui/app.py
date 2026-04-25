from pathlib import Path

import streamlit as st

from src.config import AppConfig
from src.env import load_env
from src.indexing.store import load_chunks
from src.pipeline import ask_pipeline, ingest_pipeline


def _save_uploaded_files(upload_dir: Path, files) -> int:
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        target = upload_dir / f.name
        target.write_bytes(f.getbuffer())
        saved += 1
    return saved


def _index_status(index_dir: Path) -> tuple[bool, int]:
    chunks = load_chunks(index_dir)
    return (len(chunks) > 0, len(chunks))


def main():
    load_env()
    st.set_page_config(page_title="SLM Assistant", page_icon=":robot_face:", layout="wide")
    st.title("SLM Assistant - Document Chat")

    raw_dir = Path("data/raw")
    index_dir = Path("data/index")
    cfg = AppConfig()

    with st.sidebar:
        st.header("Configuracion")
        embedding_model = st.text_input(
            "Embedding model",
            value="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        top_k = st.slider("Top K contexto", min_value=1, max_value=12, value=5)
        use_llm = st.checkbox("Usar LLM generativo", value=True)
        llm_provider = st.selectbox("Proveedor LLM", ["openai", "ollama", "adapter"], index=2)
        llm_model = st.text_input("LLM model", value="gpt-4o-mini")
        llm_base_model = st.text_input("Base model (adapter)", value="Qwen/Qwen2.5-0.5B-Instruct")
        llm_adapter_dir = st.text_input("Adapter dir", value="D:/slm_work/out/finetune_qwen05b_casual_500/adapter")

        st.divider()
        st.subheader("Cargar documentos")
        uploaded_files = st.file_uploader(
            "Sube archivos (pdf/docx/pptx/xlsx/txt/csv/json/imagenes)",
            accept_multiple_files=True,
        )
        if st.button("Guardar y reindexar", use_container_width=True):
            if not uploaded_files:
                st.warning("No seleccionaste archivos.")
            else:
                total = _save_uploaded_files(raw_dir, uploaded_files)
                total_chunks, faiss_ok, changed = ingest_pipeline(
                    input_dir=raw_dir,
                    index_dir=index_dir,
                    config=cfg,
                    embedding_model=embedding_model,
                )
                st.success(
                    f"Guardados {total} archivos y reindexado listo. chunks={total_chunks}, changed_files={changed}, semantic={faiss_ok}"
                )

        if st.button("Reindexar documentos", use_container_width=True):
            total_chunks, faiss_ok, changed = ingest_pipeline(
                input_dir=raw_dir,
                index_dir=index_dir,
                config=cfg,
                embedding_model=embedding_model,
            )
            st.success(
                f"Reindexado listo. chunks={total_chunks}, changed_files={changed}, semantic={faiss_ok}"
            )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    has_index, chunk_count = _index_status(index_dir)
    if not has_index:
        st.warning(
            "No hay indice de documentos. Sube archivos y pulsa 'Guardar y reindexar' o pulsa 'Reindexar documentos'."
        )
    else:
        st.caption(f"Indice activo: {chunk_count} chunks")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Escribe tu pregunta sobre tus documentos...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                if not has_index:
                    answer = (
                        "Todavia no tengo documentos indexados. "
                        "Sube archivos en la barra lateral y pulsa 'Guardar y reindexar'."
                    )
                else:
                    answer = ask_pipeline(
                        index_dir=index_dir,
                        question=prompt,
                        top_k=top_k,
                        embedding_model=embedding_model,
                        use_llm=use_llm,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        llm_base_model=llm_base_model,
                        llm_adapter_dir=llm_adapter_dir,
                    )
                    if answer.startswith("Respuesta basada en documentos:"):
                        st.info(
                            "No se pudo usar el LLM configurado y se uso fallback de contexto crudo. "
                            "Verifica proveedor/modelo/adapter."
                        )
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
