"""Motor LLM base de TiendaSur (Preentrega 2), con Gemini (API compatible con el SDK de OpenAI).

Recibe una consulta y un id_pedido opcional, llama al modelo, valida la salida
contra el contrato Salida, reintenta una vez si falla y devuelve un Resultado
estructurado con tokens, costo y latencia.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

load_dotenv()

RUTA_PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "sistema_clasificacion.txt"
MODELO_POR_DEFECTO = "gemini-3.5-flash-lite"
URL_GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
MAX_REINTENTOS = 1  # total de intentos = 1 + MAX_REINTENTOS


# ---------------------------------------------------------------- Contrato

class Categoria(str, Enum):
    ESTADO_PEDIDO = "estado_pedido"
    CAMBIO = "cambio"
    DEVOLUCION = "devolucion"
    OTRA = "otra"


class Entrada(BaseModel):
    consulta: str = Field(..., min_length=5, max_length=1000)
    id_pedido: str | None = Field(default=None, pattern=r"^TS-\d{6}$")

    @field_validator("consulta")
    @classmethod
    def limpiar_y_enmascarar(cls, v: str) -> str:
        """Normaliza espacios y oculta tarjetas y DNI antes de enviar al modelo."""
        v = " ".join(v.split())
        v = re.sub(r"\b(?:\d[ -]?){13,19}\b", "[TARJETA] ", v)
        v = re.sub(r"\b\d{1,2}\.?\d{3}\.?\d{3}\b", "[DNI]", v)
        return v.strip()


class Salida(BaseModel):
    categoria: Categoria
    respuesta_sugerida: str = Field(..., min_length=10, max_length=600)
    requiere_humano: bool
    confianza: float = Field(..., ge=0, le=1)


class Metricas(BaseModel):
    input_tokens: int
    output_tokens: int
    costo_usd: float | None
    latencia_ms: float
    intentos: int


class Resultado(BaseModel):
    ok: bool
    salida: Salida | None = None
    error: dict[str, Any] | None = None
    metricas: Metricas | None = None


# ---------------------------------------------------------------- Utilidades

def errores_de_validacion(e: ValidationError) -> list[dict]:
    return [
        {"campo": ".".join(str(p) for p in err["loc"]) or "(raiz)",
         "mensaje": err["msg"], "tipo": err["type"]}
        for err in e.errors()
    ]


def extraer_json(texto: str) -> Any:
    """Quita cercos ```json``` si el modelo los agrega, y parsea."""
    return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", texto.strip()))


def calcular_costo(tokens_in: int, tokens_out: int) -> float | None:
    p_in = os.getenv("PRECIO_INPUT_USD_POR_MTOK")
    p_out = os.getenv("PRECIO_OUTPUT_USD_POR_MTOK")
    if not p_in or not p_out:
        return None
    return round((tokens_in * float(p_in) + tokens_out * float(p_out)) / 1_000_000, 7)


_cliente: openai.OpenAI | None = None


def llamar_modelo(mensajes: list[dict]) -> tuple[str, int, int, float]:
    """Devuelve texto, tokens de entrada, tokens de salida y latencia en ms."""
    global _cliente
    if _cliente is None:
        _cliente = openai.OpenAI(api_key=os.getenv("GEMINI_API_KEY") or "sin-clave",
                                 base_url=URL_GEMINI,
                                 timeout=60, max_retries=1)
    t0 = time.perf_counter()
    resp = _cliente.chat.completions.create(
        model=os.getenv("GEMINI_MODEL") or MODELO_POR_DEFECTO,
        max_tokens=1000,
        messages=mensajes,
    )
    latencia = (time.perf_counter() - t0) * 1000
    return (resp.choices[0].message.content or "",
            resp.usage.prompt_tokens,
            # incluye los tokens de razonamiento, que tambien se cobran
            resp.usage.total_tokens - resp.usage.prompt_tokens, latencia)


def _error_api(codigo: str, detalle: Exception) -> Resultado:
    return Resultado(ok=False, error={"codigo": codigo, "detalle": str(detalle)[:300]})


# ---------------------------------------------------------------- Motor

def procesar(consulta: str, id_pedido: str | None = None,
             ruta_prompt: Path = RUTA_PROMPT) -> Resultado:
    try:
        entrada = Entrada(consulta=consulta, id_pedido=id_pedido)
    except ValidationError as e:
        return Resultado(ok=False, error={"codigo": "ENTRADA_INVALIDA",
                                          "errores": errores_de_validacion(e)})

    mensajes = [
        {"role": "system", "content": ruta_prompt.read_text(encoding="utf-8")},
        {"role": "user", "content": entrada.model_dump_json()},
    ]
    total_in = total_out = 0
    latencia_total = 0.0
    errores: list[dict] = []

    def metricas(intentos: int) -> Metricas:
        return Metricas(input_tokens=total_in, output_tokens=total_out,
                        costo_usd=calcular_costo(total_in, total_out),
                        latencia_ms=round(latencia_total, 1), intentos=intentos)

    for intento in range(1, 2 + MAX_REINTENTOS):
        try:
            texto, t_in, t_out, latencia = llamar_modelo(mensajes)
        except openai.RateLimitError as e:
            return _error_api("LIMITE_DE_USO", e)
        except openai.APITimeoutError as e:
            return _error_api("TIEMPO_AGOTADO", e)
        except openai.APIConnectionError as e:
            return _error_api("SIN_CONEXION", e)
        except openai.APIStatusError as e:
            return _error_api(f"HTTP_{e.status_code}", e)
        except openai.OpenAIError as e:  # incluye clave no configurada
            return _error_api("ERROR_API", e)

        total_in += t_in
        total_out += t_out
        latencia_total += latencia

        try:
            salida = Salida.model_validate(extraer_json(texto))
        except (json.JSONDecodeError, ValidationError) as e:
            errores = (errores_de_validacion(e) if isinstance(e, ValidationError)
                       else [{"campo": "(raiz)", "mensaje": "La salida no es JSON valido",
                              "tipo": "json_invalid"}])
            print(f"[intento {intento}] salida invalida: "
                  + "; ".join(f"{x['campo']}: {x['mensaje']}" for x in errores),
                  file=sys.stderr, flush=True)
            mensajes.append({"role": "assistant", "content": texto})
            mensajes.append({"role": "user", "content":
                             "Tu respuesta no cumple el contrato. Errores: "
                             + json.dumps(errores, ensure_ascii=False)
                             + ". Respondé de nuevo SOLO con el JSON corregido."})
            continue

        return Resultado(ok=True, salida=salida, metricas=metricas(intento))

    return Resultado(ok=False, error={"codigo": "SALIDA_INVALIDA", "errores": errores},
                     metricas=metricas(1 + MAX_REINTENTOS))


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description="Motor de consultas de TiendaSur")
    ap.add_argument("consulta", nargs="?")
    ap.add_argument("--id", dest="id_pedido")
    ap.add_argument("--lote", help="JSON con lista de {consulta, id_pedido}")
    ap.add_argument("--csv", help="Ruta del CSV con la tabla de medicion")
    ap.add_argument("--prompt", type=Path, default=RUTA_PROMPT,
                    help="Archivo de prompt (para forzar el caso de error)")
    args = ap.parse_args()

    if args.lote:
        items = json.loads(Path(args.lote).read_text(encoding="utf-8"))
    elif args.consulta:
        items = [{"consulta": args.consulta, "id_pedido": args.id_pedido}]
    else:
        ap.error("Pasa una consulta o --lote")

    filas = []
    for i, it in enumerate(items, 1):
        print(f"Consultando {i} de {len(items)}...", file=sys.stderr, flush=True)
        r = procesar(it["consulta"], it.get("id_pedido"), args.prompt)
        print(r.model_dump_json(indent=2, exclude_none=True))
        m = r.metricas
        filas.append({
            "#": i, "consulta": it["consulta"], "valido": r.ok,
            "tokens_in": m.input_tokens if m else None,
            "tokens_out": m.output_tokens if m else None,
            "costo_usd": m.costo_usd if m else None,
            "latencia_ms": m.latencia_ms if m else None,
        })

    if args.lote:
        print("\n# | valido | tokens_in | tokens_out | costo_usd | latencia_ms")
        columnas = ["tokens_in", "tokens_out", "costo_usd", "latencia_ms"]
        for f in filas:
            print(" | ".join(str(f[c]) for c in ["#", "valido", *columnas]))
        promedios = []
        for c in columnas:
            valores = [f[c] for f in filas if f[c] is not None]
            promedios.append(str(round(sum(valores) / len(valores), 7)) if valores else "-")
        print("promedio | - | " + " | ".join(promedios))

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)


if __name__ == "__main__":
    main()
