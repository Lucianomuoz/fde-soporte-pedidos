"""RAG con permisos y búsqueda híbrida de TiendaSur (Preentrega 3).

Uso:
  python src/rag.py ingestar
  python src/rag.py preguntar "¿Cuántos días tengo para un cambio?" --usuario ana
  python src/rag.py comparar
  python src/rag.py medir
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import chromadb
from pydantic import ValidationError

from motor import (Entrada, Salida, calcular_costo, errores_de_validacion,
                   extraer_json, llamar_modelo)

RAIZ = Path(__file__).resolve().parent.parent
DOCS = RAIZ / "documentos"
BASE = str(RAIZ / "chroma_db")
PROMPT_RAG = RAIZ / "prompts" / "sistema_rag.txt"
MODELO_EMBEDDING = "intfloat/multilingual-e5-base"

ROLES = ["atencion", "supervisor"]   # los dos roles de la ficha PE1
# En producción el rol viene del inicio de sesión, nunca de lo que escribe el usuario.
USUARIOS = {"ana": "atencion", "sergio": "supervisor"}
CONFIGS = {"A": {"estrategia": "fijo", "tamano": 200},       # fragmentos chicos
           "B": {"estrategia": "seccion", "tamano": 800}}    # un fragmento por sección
CONFIG_ELEGIDA = "B"   # cambiar según el resultado de "medir"
UMBRAL = 0.83          # calibrado con "medir": entre las preguntas sin respuesta y las respondibles
K = 3
RRF_K = 60


# ------------------------------------------------------------- Embeddings
_modelo = None


def vectorizar(textos: list[str], tipo: str) -> list[list[float]]:
    """tipo: 'passage' para documentos, 'query' para preguntas (lo exige e5)."""
    global _modelo
    if _modelo is None:
        from sentence_transformers import SentenceTransformer
        _modelo = SentenceTransformer(MODELO_EMBEDDING)
    return _modelo.encode([f"{tipo}: {t}" for t in textos], normalize_embeddings=True).tolist()


# ------------------------------------------------------------- Ingesta
def leer_documento(ruta: Path) -> tuple[dict, str]:
    _, cabecera, cuerpo = ruta.read_text(encoding="utf-8").split("---", 2)
    meta = dict(linea.split(":", 1) for linea in cabecera.strip().splitlines())
    roles = [r.strip() for r in meta["roles"].split(",")]
    if set(roles) - set(ROLES):
        raise ValueError(f"{ruta.name}: roles no definidos {set(roles) - set(ROLES)}")
    return {"documento": meta["documento"].strip(), "roles": roles}, cuerpo.strip()


def cortar(texto: str, tamano: int) -> list[str]:
    """Agrupa oraciones completas hasta `tamano`; repite la última como solapamiento."""
    oraciones = [o.strip() for o in re.split(r"(?<=[.!?])\s+|\n+", texto) if o.strip()]
    trozos, actual = [], []
    for o in oraciones:
        if actual and len(" ".join(actual + [o])) > tamano:
            trozos.append(" ".join(actual))
            ultima = actual[-1]
            actual = [ultima] if len(ultima) < tamano * 0.3 else []
        actual.append(o)
    if actual:
        trozos.append(" ".join(actual))
    return trozos


def fragmentar(cuerpo: str, config: str) -> list[tuple[str, str]]:
    cfg = CONFIGS[config]
    salida = []
    for bloque in re.split(r"^## ", cuerpo, flags=re.M)[1:]:
        seccion, _, texto = bloque.partition("\n")
        for trozo in cortar(texto.strip(), cfg["tamano"]):
            # la configuración por sección antepone el título como contexto
            if cfg["estrategia"] == "seccion":
                trozo = f"{seccion}. {trozo}"
            salida.append((seccion.strip(), trozo))
    return salida


def ingestar(carpeta: Path = DOCS, config: str = CONFIG_ELEGIDA, mostrar: bool = True):
    """Fragmenta, vectoriza y guarda en ChromaDB. Devuelve la colección."""
    ids, textos, metadatos = [], [], []
    for ruta in sorted(Path(carpeta).glob("*.md")):
        doc, cuerpo = leer_documento(ruta)
        for i, (seccion, texto) in enumerate(fragmentar(cuerpo, config)):
            meta = {"documento": doc["documento"], "seccion": seccion, "chunk_index": i}
            for rol in ROLES:
                meta[f"rol_{rol}"] = rol in doc["roles"]
            ids.append(f"{doc['documento']}#{i}")
            textos.append(texto)
            metadatos.append(meta)
    cliente = chromadb.PersistentClient(path=BASE)
    nombre = f"tiendasur_{config}"
    if nombre in [getattr(c, "name", c) for c in cliente.list_collections()]:
        cliente.delete_collection(nombre)          # re-ingestar no duplica
    col = cliente.create_collection(nombre, metadata={"hnsw:space": "cosine"})
    col.add(ids=ids, documents=textos, metadatas=metadatos,
            embeddings=vectorizar(textos, "passage"))
    if mostrar:
        documentos = len({m["documento"] for m in metadatos})
        print(f"Ingesta {config}: {documentos} documentos, {len(ids)} fragmentos")
        print("Ejemplo de metadatos:", json.dumps(metadatos[0], ensure_ascii=False, indent=2))
    return col


def coleccion(config: str = CONFIG_ELEGIDA):
    return chromadb.PersistentClient(path=BASE).get_collection(f"tiendasur_{config}")


# ------------------------------------------------------------- Búsqueda
def tokenizar(texto: str) -> list[str]:
    """Un código como DEV-4201 cuenta entero y también por partes, para encontrar "4201"."""
    terminos = []
    for t in re.findall(r"[a-záéíóúñü0-9]+(?:-[a-záéíóúñü0-9]+)*", texto.lower()):
        terminos.append(t)
        if "-" in t:
            terminos += t.split("-")
    return terminos


def bm25(consulta: str, docs: dict[str, str], k1=1.5, b=0.75) -> list[str]:
    tokens = {i: tokenizar(t) for i, t in docs.items()}
    n = len(tokens)
    promedio = sum(map(len, tokens.values())) / n
    df = Counter(t for ts in tokens.values() for t in set(ts))
    puntajes = {}
    for i, ts in tokens.items():
        tf = Counter(ts)
        puntajes[i] = sum(
            math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5)) * tf[q] * (k1 + 1)
            / (tf[q] + k1 * (1 - b + b * len(ts) / promedio))
            for q in tokenizar(consulta) if q in tf)
    return [i for i in sorted(puntajes, key=puntajes.get, reverse=True) if puntajes[i] > 0]


def buscar(consulta: str, usuario: str, k: int = K, modo: str = "hibrida", col=None) -> list[dict]:
    """Devuelve fragmentos con documento, fragmento_id, texto, puntaje y similitud."""
    col = col if col is not None else coleccion()
    rol = USUARIOS[usuario]                       # usuario desconocido: error, no acceso
    where = {f"rol_{rol}": True}                  # PRE-FILTRO de permisos
    permitidos = col.get(where=where)
    if not permitidos["ids"]:
        return []
    textos = dict(zip(permitidos["ids"], permitidos["documents"]))
    metas = dict(zip(permitidos["ids"], permitidos["metadatas"]))
    r = col.query(query_embeddings=vectorizar([consulta], "query"),
                  n_results=len(textos), where=where)
    similitud = {i: 1 - d for i, d in zip(r["ids"][0], r["distances"][0])}
    if modo == "vectorial":
        ranking = [(i, similitud[i]) for i in r["ids"][0]]
    else:                                         # híbrida: fusión RRF
        puntajes: dict[str, float] = {}
        for lista in (r["ids"][0], bm25(consulta, textos)):
            for pos, i in enumerate(lista, 1):
                puntajes[i] = puntajes.get(i, 0) + 1 / (RRF_K + pos)
        ranking = sorted(puntajes.items(), key=lambda x: -x[1])
    return [{"documento": metas[i]["documento"], "fragmento_id": i, "texto": textos[i],
             "seccion": metas[i]["seccion"], "puntaje": round(p, 4), "similitud": round(similitud.get(i, 0), 4)}
            for i, p in ranking[:k]]


# ------------------------------------------------------------- Respuesta
def construir_prompt(consulta: str, fragmentos: list[dict]) -> str:
    bloques = "\n\n".join(f"[{f['documento']} · {f['seccion']}] {f['texto']}" for f in fragmentos)
    return f"FRAGMENTOS:\n{bloques}\n\nCONSULTA: {consulta}"


def _derivar(motivo: str, **extra) -> dict:
    salida = Salida(categoria="otra", respuesta_sugerida=motivo,
                    requiere_humano=True, confianza=0.0)
    return {**salida.model_dump(mode="json"), "fuentes": [], **extra}


def responder(entrada: Entrada, usuario: str = "ana", col=None) -> dict:
    """Devuelve los campos de Salida más la lista de fuentes."""
    fragmentos = buscar(entrada.consulta, usuario, col=col)
    if not fragmentos or max(f["similitud"] for f in fragmentos) < UMBRAL:
        return _derivar("No encontré información suficiente. Te derivo con una persona.")
    mensajes = [{"role": "system", "content": PROMPT_RAG.read_text(encoding="utf-8")},
                {"role": "user", "content": construir_prompt(entrada.model_dump_json(), fragmentos)}]
    errores = []
    t_in = t_out = 0
    latencia = 0.0
    for _ in range(2):                            # un reintento, como en la PE2
        try:
            texto, a, b, ms = llamar_modelo(mensajes)
        except Exception as e:                    # límite de uso, conexión, clave
            return _derivar("No pude consultar el modelo. Te derivo con una persona.",
                            error=str(e)[:200])
        t_in, t_out, latencia = t_in + a, t_out + b, latencia + ms
        try:
            salida = Salida.model_validate(extraer_json(texto))
        except (json.JSONDecodeError, ValidationError) as e:
            errores = errores_de_validacion(e) if isinstance(e, ValidationError) else ["JSON inválido"]
            mensajes += [{"role": "assistant", "content": texto},
                         {"role": "user", "content": f"No cumple el contrato: {errores}. Devolvé solo el JSON."}]
            continue
        fuentes = [{"documento": f["documento"], "seccion": f["seccion"],
                    "fragmento_id": f["fragmento_id"]} for f in fragmentos]
        return {**salida.model_dump(mode="json"), "fuentes": fuentes,
                "metricas": {"input_tokens": t_in, "output_tokens": t_out,
                             "costo_usd": calcular_costo(t_in, t_out), "latencia_ms": round(latencia, 1)}}
    return _derivar("No pude validar la respuesta. Te derivo con una persona.", error=errores)


# ------------------------------------------------------------- Comandos
def comparar() -> None:
    """Prueba consultas con un código o nombre exacto y muestra dónde gana la híbrida."""
    col = coleccion()
    # (consulta, texto exacto que debe tener el primer resultado)
    casos = [
        ("me llegó roto, el código es DEV-4012", "DEV-4012"),
        ("quiero cambiar el color, me figura DEV-4102", "DEV-4102"),
        ("me arrepentí de la compra, código DEV-4120", "DEV-4120"),
        ("tiene una falla de costura y dice DEV-4201", "DEV-4201"),
        ("producto equivocado DEV-4021", "DEV-4021"),
        ("el talle no es el correcto DEV-4210", "DEV-4210"),
        ("4012", "DEV-4012"), ("4120", "DEV-4120"), ("4201", "DEV-4201"),
        ("garantía de la zapatilla de running ZAP-3310", "ZAP-3310"),
        ("la zapatilla urbana ZAP-3301", "ZAP-3301"),
        ("el buzo canguro BUZ-2004", "BUZ-2004"),
        ("la remera deportiva REM-1021", "REM-1021"),
        ("me demoraron el envío, tengo DEMORA15", "DEMORA15"),
        ("cambio fuera de plazo EXC-07", "EXC-07"),
        ("450", "Colón 450"),
    ]
    ganadas = []
    for q, esperado in casos:
        tops = {m: buscar(q, "sergio", k=1, modo=m, col=col)[0] for m in ("vectorial", "hibrida")}
        ok = {m: esperado.lower() in t["texto"].lower() for m, t in tops.items()}
        if ok["hibrida"] and not ok["vectorial"]:
            ganadas.append((q, tops))
        print(f"{'ACIERTA' if ok['vectorial'] else 'FALLA':<8}{'ACIERTA' if ok['hibrida'] else 'FALLA':<8}{q}")
    print(f"(columnas: vectorial, híbrida)\n\nLa híbrida acierta y la vectorial falla en "
          f"{len(ganadas)} de {len(casos)} consultas")
    for q, tops in ganadas:
        print(f"\n### {q}")
        for modo, t in tops.items():
            print(f"  {modo:<10} {t['fragmento_id']}: {t['texto'][:80]}")


def medir() -> None:
    preguntas = json.loads((RAIZ / "preguntas.json").read_text(encoding="utf-8"))
    for config in CONFIGS:
        col = ingestar(config=config, mostrar=False)
        aciertos = {1: 0, K: 0}
        print(f"\n== Configuración {config} {CONFIGS[config]} ({col.count()} fragmentos)")
        for p in preguntas:
            frags = buscar(p["pregunta"], p["usuario"], col=col)
            docs = [f["documento"] for f in frags]
            puesto = docs.index(p["documento"]) + 1 if p["documento"] in docs else None
            if puesto:
                aciertos[K] += 1
                aciertos[1] += puesto == 1
            print(f"  {p['id']:>2} {p['tipo']:<13} puesto={puesto or '-'}  "
                  f"similitud_max={max(f['similitud'] for f in frags):.3f}")
        con_doc = sum(1 for p in preguntas if p["documento"])
        for k, n in aciertos.items():
            print(f"  top-{k}: {n}/{con_doc} preguntas con documento")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["ingestar", "preguntar", "comparar", "medir"])
    ap.add_argument("consulta", nargs="?")
    ap.add_argument("--usuario", default="ana", choices=list(USUARIOS))
    args = ap.parse_args()
    if args.comando == "ingestar":
        ingestar()
    elif args.comando == "preguntar":
        if not args.consulta:
            ap.error("falta la consulta")
        r = responder(Entrada(consulta=args.consulta), args.usuario)
        print(json.dumps(r, ensure_ascii=False, indent=2))
    elif args.comando == "comparar":
        comparar()
    else:
        medir()


if __name__ == "__main__":
    main()


