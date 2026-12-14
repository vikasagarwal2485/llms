"""Local HTTP API that runs every trained task on the text it is given, and routes requests (`/route`).

Usage: python -m classifier_model.server [--artifacts artifacts] [--host 127.0.0.1] [--port 8000] [--device auto]
       [--taxonomy tasks/routing/taxonomy.yaml] [--route-default-backend classifier|llm]
       [--llm-base-url URL --llm-model NAME [--llm-api-key-env VAR] [--llm-timeout 60] [--llm-reasoning]
       [--llm-reasoning-effort none|low|medium|high]]
"""

import argparse
import logging

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from classifier_model.llm_backend import LLMBackend, LLMConfig
from classifier_model.multitask import MultiTaskClassifier
from classifier_model.routing import ClassifierBackend, RoutingError
from classifier_model.taxonomy import DEFAULT_PATH, TaxonomyError, load_taxonomy

logger = logging.getLogger("classifier_model.server")

MAX_BATCH = 64


class TextsRequest(BaseModel):
    text: str | None = None
    texts: list[str] | None = None

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.text is None) == (self.texts is None):
            raise ValueError("Provide exactly one of 'text' or 'texts'")
        texts = [self.text] if self.text is not None else self.texts
        if not texts:
            raise ValueError("'texts' must contain at least one text")
        if len(texts) > MAX_BATCH:
            raise ValueError(f"At most {MAX_BATCH} texts per request; got {len(texts)}")
        if any(not t.strip() for t in texts):
            raise ValueError("Texts must be non-empty strings")
        return self

    def inputs(self):
        return [self.text] if self.text is not None else self.texts


class ClassifyRequest(TextsRequest):
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class RouteRequest(TextsRequest):
    model_config = {"extra": "forbid"}
    backend: Literal["classifier", "llm"] | None = None


def _filter(results, min_confidence):
    if min_confidence is None:
        return results
    return {task: r for task, r in results.items() if r["confidence"] >= min_confidence}


def create_app(artifacts_dir="artifacts", device="auto", *, taxonomy_path=DEFAULT_PATH, route_default_backend="classifier",
               llm_config=None, llm_transport=None):
    classifier = MultiTaskClassifier.load(artifacts_dir, device)
    app = FastAPI(title="GPT-2 text classifiers")
    try:
        taxonomy = load_taxonomy(taxonomy_path)
    except TaxonomyError as e:
        taxonomy = None
        logger.error("Routing is unavailable: %s", e)
    backends = {}
    if taxonomy is not None:
        backends["classifier"] = ClassifierBackend(classifier, taxonomy)
        if llm_config is not None:
            backends["llm"] = LLMBackend(llm_config, taxonomy, transport=llm_transport)

    @app.get("/health")
    def health():
        return {"status": "ok", "tasks_loaded": len(classifier.tasks)}

    @app.get("/tasks")
    def tasks():
        return {"tasks": [
            {"task": t.name, "description": t.description, "labels": t.label_names, "version": t.version}
            for t in classifier.tasks.values()
        ]}

    @app.post("/classify")
    def classify(request: ClassifyRequest):
        if not classifier.tasks:
            raise HTTPException(status_code=503, detail="No tasks are loaded")
        texts = [request.text] if request.text is not None else request.texts
        results = [_filter(r, request.min_confidence) for r in classifier.predict(texts)]
        return {"results": results[0] if request.text is not None else results}

    @app.get("/taxonomy")
    def get_taxonomy():
        if taxonomy is None:
            raise HTTPException(status_code=503, detail="No routing taxonomy is loaded")
        return taxonomy.describe()

    @app.post("/route")
    def route(request: RouteRequest):
        if taxonomy is None:
            raise HTTPException(status_code=503, detail="No routing taxonomy is loaded")
        name = request.backend or route_default_backend
        backend = backends.get(name)
        if backend is None:
            raise HTTPException(status_code=503, detail=f"The {name} routing backend is not configured")
        try:
            answers = backend.route(request.inputs())
        except RoutingError as e:
            raise HTTPException(status_code=e.status, detail=e.message) from None
        dumped = [a.model_dump() for a in answers]
        return {"result": dumped[0]} if request.text is not None else {"results": dumped}

    return app


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts", help="Directory containing model bundles")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--taxonomy", default=str(DEFAULT_PATH), help="Routing taxonomy file")
    parser.add_argument("--route-default-backend", choices=["classifier", "llm"], default="classifier",
                        help="Backend POST /route uses when the request names none")
    parser.add_argument("--llm-base-url", help="OpenAI-compatible endpoint for the llm routing backend, "
                        "e.g. http://localhost:11434 (Ollama) or https://api.openai.com/v1")
    parser.add_argument("--llm-model", help="Model for the llm routing backend, e.g. qwen3:8b or o3-mini")
    parser.add_argument("--llm-api-key-env", help="NAME of the environment variable holding the endpoint's API key")
    parser.add_argument("--llm-timeout", type=float, default=60.0, help="Seconds to wait for the llm endpoint")
    parser.add_argument("--llm-reasoning", action="store_true",
                        help="The model is a reasoning model (e.g. o3-mini): send no sampling parameters")
    parser.add_argument("--llm-reasoning-effort", help="Sent as reasoning_effort: 'none' turns off qwen3 thinking on "
                        "Ollama; 'low', 'medium' or 'high' for o3-mini")
    args = parser.parse_args(argv)
    if bool(args.llm_base_url) != bool(args.llm_model):
        parser.error("--llm-base-url and --llm-model go together")
    llm = (LLMConfig(args.llm_base_url, args.llm_model, args.llm_api_key_env, args.llm_timeout, args.llm_reasoning,
                     args.llm_reasoning_effort)
           if args.llm_base_url else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_app(args.artifacts, args.device, taxonomy_path=args.taxonomy,
                     route_default_backend=args.route_default_backend, llm_config=llm)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
