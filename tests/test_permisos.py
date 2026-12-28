"""Un test de permisos por rol. Ejecutar: python tests/test_permisos.py (después de ingestar)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rag import buscar, construir_prompt  # noqa: E402

CONSULTAS = ["márgenes por categoría", "excepción EXC-07", "devolución de más de 150.000 pesos"]
RESTRINGIDOS = {"excepciones_supervisor", "margenes_supervisor"}


def documentos(usuario):
    return {f["documento"] for q in CONSULTAS for f in buscar(q, usuario, k=50)}


def test_atencion_no_ve_margenes_ni_excepciones():
    assert documentos("ana").isdisjoint(RESTRINGIDOS)


def test_atencion_no_recibe_texto_restringido_en_el_prompt():
    for q in CONSULTAS:
        prompt = construir_prompt(q, buscar(q, "ana", k=50))
        for marca in ("EXC-07 permite", "DEMORA15", "55 por ciento", "historial del cliente"):
            assert marca not in prompt, marca


def test_supervisor_ve_margenes_y_excepciones():
    assert RESTRINGIDOS <= documentos("sergio")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    fallas = 0
    for t in tests:
        try:
            t()
            print("OK   ", t.__name__)
        except AssertionError as e:
            fallas += 1
            print("FALLA", t.__name__, e)
    print(f"\n{len(tests) - fallas}/{len(tests)} tests de permisos pasaron")
    sys.exit(1 if fallas else 0)
