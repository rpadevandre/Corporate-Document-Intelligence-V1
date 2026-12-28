# Corporate Document Intelligence (Python)

Proyecto base para:
- leer documentos multiformato (PDF, DOCX, PPTX, XLSX, TXT, CSV, JSON, imagenes con OCR),
- indexarlos para RAG,
- responder preguntas con fuentes,
- generar salidas editables en DOCX, PPTX, XLSX y estructura para Canva.

## Quickstart

1. Crear entorno virtual:
   - `python -m venv .venv`
   - Windows: `.venv\\Scripts\\activate`
2. Instalar dependencias:
   - `pip install -r requirements.txt`
3. Ingerir y crear indice:
   - `python -m src.main ingest --input_dir data/raw --index_dir data/index`
4. Consultar:
   - `python -m src.main ask --index_dir data/index --question "Resume los puntos clave"`
5. Exportar resultados:
   - `python -m src.main export --format docx --output out/reporte.docx --title "Reporte"`
6. Evaluar calidad rapida (JSONL):
   - `python -m src.main evaluate --index_dir data/index --qa_file data/eval/qa.jsonl`
7. Evaluacion avanzada (RAGAS/DeepEval):
   - `python -m src.main evaluate-advanced --framework ragas --index_dir data/index --qa_file data/eval/qa.jsonl --profile local_safe`
8. Interfaz web (chat + carga de documentos):
   - `streamlit run src/ui/app.py`

## Estructura

- `src/ingestion/`: carga de archivos por formato.
- `src/indexing/`: chunking y embeddings/index simple.
- `src/retrieval/`: recuperacion de contexto.
- `src/output/`: tema corporativo + exportadores.
- `src/pipeline.py`: orquestacion principal.
- `src/ui/app.py`: interfaz Streamlit para chatear y subir archivos.

## Nota

Este scaffold ya incluye recuperacion semantica con `LangChain + FAISS + sentence-transformers`.
Si alguna dependencia semantica falla, usa fallback lexical automaticamente.
La ingesta usa manifiesto por hash para detectar cambios y reportar archivos modificados.

## Modo semantico (recomendado)

- Ingerir con embeddings:
  - `python -m src.main ingest --input_dir data/raw --index_dir data/index --embedding_model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Preguntar:
  - `python -m src.main ask --index_dir data/index --question "Cuales son los riesgos del proyecto?" --embedding_model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

## Interfaz web (recomendada para pruebas)

- Levantar UI:
  - `streamlit run src/ui/app.py`
- Desde la barra lateral puedes:
  - Subir documentos nuevos a `data/raw`
  - Reindexar con un click
  - Configurar proveedor LLM (`openai`, `ollama`, `adapter`)
  - Chatear con tus documentos en tiempo real

Ya se incluyeron documentos de ejemplo en `data/raw`:
- `company_overview.txt`
- `faq_service.json`
- `delivery_metrics.csv`

## Perfiles de ejecucion

Puedes usar perfiles listos para no pasar muchos flags:
- `local_safe`: Ollama local cuantizado, estable para uso diario.
- `quality_api`: proveedor OpenAI-compatible con calidad alta.
- `adapter_fast`: usa tu adapter LoRA fine-tuned local.

Ejemplos:
- `python -m src.main ask --index_dir data/index --question "Resumen ejecutivo" --profile local_safe`
- `python -m src.main ask --index_dir data/index --question "Resumen ejecutivo" --profile quality_api`
- `python -m src.main ask --index_dir data/index --question "Resumen ejecutivo" --profile adapter_fast`

## Modo LLM (opcional)

Para respuestas redactadas por LLM con citas, configura:
- `OPENAI_API_KEY` (requerido)
- `OPENAI_BASE_URL` (opcional, si usas proveedor OpenAI-compatible)

Ejemplo:
- `python -m src.main ask --index_dir data/index --question "Dame un resumen ejecutivo con fuentes" --use_llm --llm_model gpt-4o-mini`

Si no hay clave o falla el proveedor, el sistema hace fallback automatico a respuesta local basada en contexto.

### Usar adapter fine-tuned directo en `ask`

Despues de entrenar QLoRA, puedes usar tu adapter como generador en el pipeline principal:

- `python -m src.main ask --index_dir data/index --question "Dame un resumen con fuentes" --use_llm --llm_provider adapter --llm_base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --llm_adapter_dir out/finetune_tinyllama/adapter`

Esto mantiene el retrieval semantico (RAG) y solo cambia el generador final por tu modelo ajustado.

## API FastAPI

Levantar API:
- `python -m src.main serve --host 127.0.0.1 --port 8000`

Documentacion Swagger:
- `http://127.0.0.1:8000/docs`

Endpoints:
- `GET /health`
- `POST /ingest`
- `POST /ask`
- `POST /evaluate`
- `POST /export`

Ejemplo `POST /ask`:
```json
{
  "index_dir": "data/index",
  "question": "Dame un resumen ejecutivo con fuentes",
  "profile": "local_safe"
}
```

Ejemplo `POST /export`:
```json
{
  "format": "docx",
  "output": "out/api_reporte.docx",
  "title": "Reporte generado por API",
  "text": "Punto 1|Punto 2|Punto 3"
}
```

## Variables de entorno

1. Copia `.env.example` a `.env`.
2. Ajusta claves/URLs segun tu proveedor.

Variables clave:
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OLLAMA_BASE_URL`
- `APP_LOG_PATH` (default `logs/app_events.jsonl`)

## Logging estructurado JSONL

El sistema registra eventos en JSONL (CLI y API):
- ingest, ask, export, evaluate
- ubicacion por default: `logs/app_events.jsonl`

## Modo local con Ollama (offline/privado)

1. Instalar Ollama y descargar un modelo cuantizado (ejemplo):
   - `ollama pull llama3.1:8b-instruct-q4_K_M`
2. Ejecutar consulta con proveedor local:
   - `python -m src.main ask --index_dir data/index --question "Resume esto en formato ejecutivo" --use_llm --llm_provider ollama --llm_model llama3.1:8b-instruct-q4_K_M`

Opcional:
- Si Ollama corre en otra URL, define `OLLAMA_BASE_URL` (default: `http://localhost:11434`).

## OCR de imagenes

Para OCR debes tener Tesseract instalado en el sistema:
- Windows: instala Tesseract OCR y asegurate de que `tesseract` este en PATH.

Archivos soportados por OCR: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`.

## Export para Canva

- Texto estructurado:
  - `python -m src.main export --format canva --output out/canva.txt --title "Campana" --text "Hook|Mensaje|CTA"`
- JSON estructurado:
  - `python -m src.main export --format canva_json --output out/canva.json --title "Campana" --text "Hook|Mensaje|CTA"`

## Traduccion a Word pagina por pagina

Se agrego el comando `translate-docx` para traducir documentos y exportarlos a Word con maquetado por pagina.

Que hace:
- Lee el archivo de entrada (recomendado: PDF para respetar paginas reales).
- Extrae contenido por pagina (o por bloques aproximados en DOCX/TXT/MD).
- Traduce cada pagina con el proveedor LLM que elijas (`openai`, `ollama`, `adapter`).
- Genera un `.docx` con:
  - Titulo del trabajo de traduccion.
  - Metadatos (archivo fuente e idioma destino).
  - Seccion por pagina: `Texto original` + `Traduccion`.
  - Salto de pagina entre secciones.

Comando base:
- `python -m src.main translate-docx --input "RUTA/archivo.pdf" --output "out/traduccion_paginas.docx" --source_lang "espanol" --target_lang "ingles" --max_pages 50 --llm_provider openai --llm_model gpt-4o-mini`

Con Ollama local:
- `python -m src.main translate-docx --input "RUTA/archivo.pdf" --output "out/traduccion_paginas.docx" --source_lang "espanol" --target_lang "ingles" --max_pages 50 --llm_provider ollama --llm_model llama3.1:8b-instruct-q4_K_M`

Con adapter local:
- `python -m src.main translate-docx --input "RUTA/archivo.pdf" --output "out/traduccion_paginas.docx" --source_lang "espanol" --target_lang "ingles" --max_pages 50 --llm_provider adapter --llm_base_model Qwen/Qwen2.5-0.5B-Instruct --llm_adapter_dir D:/slm_work/out/finetune_qwen05b_casual_500/adapter`

Notas:
- `--max_pages 50` te permite arrancar con tu test de 50 paginas.
- Para preservar paginacion real, usa PDF como entrada.
- Si no hay credenciales/API para el proveedor elegido, la traduccion puede degradarse o hacer fallback.

## Benchmark rapido

Formato `qa.jsonl` (una linea por caso):
`{"question":"...", "expected_keywords":["k1","k2"]}`

## Benchmark avanzado (librerias)

Ya puedes usar:
- `ragas` para evaluar faithfulness y relevancia.
- `deepeval` para evaluar correctness por caso.

Comandos:
- `python -m src.main evaluate-advanced --framework ragas --index_dir data/index --qa_file data/eval/qa.jsonl --profile local_safe`
- `python -m src.main evaluate-advanced --framework deepeval --index_dir data/index --qa_file data/eval/qa.jsonl --profile local_safe`
- Dataset de ejemplo listo: `data/eval/qa.sample.jsonl`

JSONL recomendado para avanzado:
`{"question":"...", "context":"...", "answer":"...", "ground_truth":"..."}`

## Fine-tuning (QLoRA) end-to-end

Esta parte esta pensada para tu hardware (RTX 2070 8GB) con parametros seguros.

### 1) Preparar dataset

Formato de entrada recomendado (`data/finetune/raw.jsonl`):
`{"question":"...", "context":"...", "answer":"...", "source":"..."}`

Tienes un ejemplo en:
- `data/finetune/raw.example.jsonl`

Generar dataset para SFT:
- `python -m src.finetuning.dataset_prep --input data/finetune/raw.example.jsonl --output data/finetune/train.jsonl`

### 2) Entrenar adapter LoRA (QLoRA 4-bit)

Comando recomendado:
- `python -m src.finetuning.train_qlora --train_file data/finetune/train.jsonl --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output_dir out/finetune_tinyllama --max_length 512 --num_epochs 1 --batch_size 1 --grad_accum 8`

Notas de seguridad:
- Empieza con `num_epochs=1`.
- Mantener `max_length=512` al inicio.
- Si hay OOM: bajar `max_length` a 384 o 256.
- Evita modelos 7B+ para entrenar local en 8GB VRAM.

### 3) Probar inferencia con adapter

- `python -m src.finetuning.infer_adapter --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --adapter_dir out/finetune_tinyllama/adapter --prompt "Pregunta: ¿Cual es el objetivo del proyecto?\nRespuesta:"`

### 4) Integrarlo al flujo RAG

Puedes usar el modelo fine-tuned como generador local (via `--llm_provider adapter`), manteniendo la recuperacion semantica de este proyecto para grounding con fuentes.

## Recomendacion Windows

Para entrenamiento mas estable con `bitsandbytes`, considera WSL2 + CUDA.
En Windows nativo puede funcionar, pero dependiendo del entorno puede requerir ajustes.
